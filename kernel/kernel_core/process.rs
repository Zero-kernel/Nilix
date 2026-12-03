use crate::fork::PAGE_REF_COUNT;
use crate::owner_lock::{OwnerCpuMutex, OwnerCpuRwLock};
use crate::signal::PendingSignals;
use crate::signal::{SigAction, NSIG};
use crate::syscall::{SyscallError, VfsStat};
use crate::time;
use alloc::alloc::{AllocError, Allocator, Global, Layout};
use alloc::{
    boxed::Box,
    string::String,
    sync::{Arc, Weak},
    vec::Vec,
};
use cap::CapTable;
use core::any::Any;
use core::ptr::NonNull;
#[cfg(feature = "kcov")]
use core::sync::atomic::AtomicPtr;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use lsm::ProcessCtx as LsmProcessCtx; // R25-7 FIX: Import LSM for task_exit hook
use mm::memory::FrameAllocator;
use mm::page_table;
use mm::{
    allocation_charge_bytes, arc_charge_bytes, try_reserve_heap, vec_charge_bytes, AdmittedMap,
    AdmittedSet, AdmittedVec, HeapCharge, HeapClass, HeapReservation, PreparedAdmittedVecCapacity,
    RetiredAdmittedVecCapacity,
};
use seccomp::{PledgeState, SeccompState};
use spin::{Mutex, Once, RwLock};
// D2-ARC: fixed held-pid registry for the alloc-free process-registry transaction.
use core::cell::Cell;
// G.1 Observability: Watchdog integration for hung-task detection
use trace::watchdog::{register_watchdog, unregister_watchdog, WatchdogConfig, WatchdogHandle};
use x86_64::{
    registers::control::{Cr3, Cr3Flags},
    structures::paging::{
        FrameAllocator as X64FrameAllocator, Page, PageTable, PageTableFlags, PhysFrame, Size4KiB,
    },
    PhysAddr, VirtAddr,
};

/// 进程ID类型
pub type ProcessId = usize;

/// R65-19 / M4-1: starvation threshold — a Ready task that waits this many timer ticks
/// without running earns one dynamic-priority boost level. Lifted to a `pub` module const
/// (was function-local in `check_and_boost_starved`) so the timer tick can gate on it
/// without calling the now-deferred boost method in IRQ (M4-1 latch-on-tick).
pub const STARVATION_THRESHOLD: u64 = 100;

/// 进程优先级（0-139，数值越小优先级越高）
pub type Priority = u8;

/// E.4 Priority Inheritance: Futex 键 (tgid, uaddr)
///
/// Used for tracking which futex a task is waiting on (for transitive PI)
/// and as keys in the PI boost map.
pub type FutexKey = (ProcessId, usize);

// ============================================================================
// Exact-lifetime process Arc admission (RF180-40)
// ============================================================================

/// Maximum number of simultaneously live process Arc control blocks.
///
/// `HeapClass::CoreProcess` is capped at 512 KiB, and the compile-time assertion
/// below proves every `Mutex<Process>` payload consumes at least 512 bytes. The
/// byte ledger therefore rejects a 1025th process Arc before this fixed, heap-
/// independent registry can be exhausted.
const PROCESS_ARC_CHARGE_SLOTS: usize = 1024;
const _: () = assert!(PROCESS_ARC_CHARGE_SLOTS <= (u16::MAX as usize) + 1);

struct ProcessArcChargeSlot {
    generation: u64,
    allocated: bool,
    charge: HeapCharge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProcessArcReleaseError {
    OutOfRange,
    StaleGeneration,
    DoubleRelease,
}

/// Fixed-capacity O(1) slot table for RF180-40 process `Arc` admission charges.
///
/// Invariant: every index in `0..next_fresh` is either live (`slots[i].is_some()`)
/// or present exactly once in `free_stack[0..free_len]`, never both.
struct ProcessArcChargeTable<const SLOTS: usize> {
    slots: [Option<ProcessArcChargeSlot>; SLOTS],
    free_stack: [u16; SLOTS],
    free_len: usize,
    next_fresh: usize,
}

impl<const SLOTS: usize> ProcessArcChargeTable<SLOTS> {
    const fn new() -> Self {
        Self {
            slots: [const { None }; SLOTS],
            free_stack: [0; SLOTS],
            free_len: 0,
            next_fresh: 0,
        }
    }

    fn install(&mut self, generation: u64, charge: HeapCharge) -> Result<u16, HeapCharge> {
        let index = if self.free_len > 0 {
            self.free_len -= 1;
            self.free_stack[self.free_len] as usize
        } else if self.next_fresh < SLOTS {
            let idx = self.next_fresh;
            self.next_fresh += 1;
            idx
        } else {
            return Err(charge);
        };

        let slot = &mut self.slots[index];
        assert!(
            slot.is_none(),
            "RF180-40 process Arc freelist returned occupied slot"
        );
        *slot = Some(ProcessArcChargeSlot {
            generation,
            allocated: false,
            charge,
        });
        Ok(index as u16)
    }

    fn slot_mut(&mut self, slot: u16) -> Option<&mut ProcessArcChargeSlot> {
        self.slots.get_mut(slot as usize).and_then(Option::as_mut)
    }

    fn try_take_charge(
        &mut self,
        slot_index: u16,
        generation: u64,
    ) -> Result<HeapCharge, ProcessArcReleaseError> {
        let Some(slot) = self.slots.get_mut(slot_index as usize) else {
            return Err(ProcessArcReleaseError::OutOfRange);
        };
        match slot.as_ref() {
            Some(entry) if entry.generation == generation => {}
            Some(_) => return Err(ProcessArcReleaseError::StaleGeneration),
            None => return Err(ProcessArcReleaseError::DoubleRelease),
        }
        let charge = slot
            .take()
            .expect("validated process Arc charge disappeared")
            .charge;
        assert!(
            self.free_len < SLOTS,
            "RF180-40 process Arc freelist overflow"
        );
        self.free_stack[self.free_len] = slot_index;
        self.free_len += 1;
        Ok(charge)
    }
}

static PROCESS_ARC_CHARGES: Mutex<ProcessArcChargeTable<PROCESS_ARC_CHARGE_SLOTS>> =
    Mutex::new(ProcessArcChargeTable::new());
static NEXT_PROCESS_ARC_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Allocator carried by every process `Arc` and `Weak` handle.
///
/// RF180-40 FIX: storing the outer-Arc charge inside `Process` released it when
/// the last strong owner destroyed the payload, even though procfs can retain a
/// `Weak` and keep the control block allocated indefinitely. The allocator owns
/// the charge in static, generation-tagged storage instead. `Arc` calls
/// `deallocate` only after the final strong and weak reference disappears; this
/// implementation deallocates the control block first and releases admission
/// second. A copied allocator is a single-use capability and cannot allocate a
/// second uncharged block.
#[derive(Clone, Copy, Debug)]
pub struct ProcessArcAllocator {
    slot: u16,
    generation: u64,
}

impl ProcessArcAllocator {
    fn try_install(charge: HeapCharge) -> Result<Self, HeapCharge> {
        let generation = match NEXT_PROCESS_ARC_GENERATION.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |current| current.checked_add(1),
        ) {
            Ok(generation) => generation,
            Err(_) => return Err(charge),
        };

        let mut table = PROCESS_ARC_CHARGES.lock();
        match table.install(generation, charge) {
            Ok(slot) => Ok(Self { slot, generation }),
            Err(returned_charge) => {
                drop(table);
                if drain_all_recycled_pcbs() > 0 {
                    let mut table = PROCESS_ARC_CHARGES.lock();
                    let slot = table.install(generation, returned_charge)?;
                    Ok(Self { slot, generation })
                } else {
                    Err(returned_charge)
                }
            }
        }
    }

    fn take_charge(self) -> HeapCharge {
        let mut table = PROCESS_ARC_CHARGES.lock();
        match table.try_take_charge(self.slot, self.generation) {
            Ok(charge) => charge,
            Err(ProcessArcReleaseError::OutOfRange) => {
                panic!("RF180-40 process Arc allocator slot out of range")
            }
            Err(ProcessArcReleaseError::StaleGeneration) => {
                panic!("RF180-40 stale process Arc allocator generation")
            }
            Err(ProcessArcReleaseError::DoubleRelease) => {
                panic!("RF180-40 process Arc charge released twice")
            }
        }
    }

    fn cancel_failed_allocation(self) {
        drop(self.take_charge());
    }
}

unsafe impl Allocator for ProcessArcAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        {
            let mut table = PROCESS_ARC_CHARGES.lock();
            let Some(entry) = table.slot_mut(self.slot) else {
                return Err(AllocError);
            };
            if entry.generation != self.generation || entry.allocated {
                return Err(AllocError);
            }
            entry.allocated = true;
        }

        match Global.allocate(layout) {
            Ok(allocation) => Ok(allocation),
            Err(error) => {
                let mut table = PROCESS_ARC_CHARGES.lock();
                if let Some(entry) = table.slot_mut(self.slot) {
                    if entry.generation == self.generation {
                        entry.allocated = false;
                    }
                }
                Err(error)
            }
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // Memory first, admission second: a concurrent creator cannot consume
        // these bytes while the old control block is still physically live.
        unsafe { Global.deallocate(ptr, layout) };
        drop(self.take_charge());
    }
}

pub type ProcessArc = Arc<OwnerCpuMutex<Process>, ProcessArcAllocator>;
pub type ProcessWeak = Weak<OwnerCpuMutex<Process>, ProcessArcAllocator>;

/// mmap 默认起始地址
// ST-K3 FIX: moved 0x4000_0000 (1 GiB) → 0x10_0000_0000 (64 GiB). The old
// window [1 GiB, 1.25 GiB) sat INSIDE the 0-4 GiB identity map that
// `create_fresh_address_space`/`deep_copy_identity_for_user` copied into every
// user address space as 2 MiB huge supervisor pages (only 4-6 MiB is split
// for the ELF image), so `map_to` failed with ParentEntryHugePage on EVERY
// frame-backed anonymous mmap — no userspace mmap had ever succeeded
// (PROT_NONE reservations skip map_page, which masked it). 64 GiB is far
// past the identity map's 4 GiB coverage (headroom for future MMIO/identity
// growth), far below USER_STACK_TOP (0x7FFF_FFFF_E000) and USER_SPACE_TOP
// (128 TiB); PDPT entries there are unused in the copied table, so map_to
// builds fresh user-accessible PD/PTs. pub(crate) so the exec reset uses THIS
// constant instead of a duplicated literal (the two sites can never drift).
// Diagnosed via the ST-K3 Phase D E6 tag: err=ParentEntryHugePage, booted
// evidence in docs/review/design/st-k3-mmap-enomem-design.md.
// Fully pub (not pub(crate)): the boot-time regression test
// `st_k3_mmap_window_clear` in the `kernel` crate walks a fresh user AS's
// tables over [DEFAULT_MMAP_BASE, +security::MMAP_MAX_OFFSET] and hard-FAILs
// if any inherited huge-page parent entry covers the window. The value is a
// layout constant, not a secret (the KASLR offset is the runtime entropy).
pub const DEFAULT_MMAP_BASE: usize = 0x10_0000_0000;

/// 页大小
const PAGE_SIZE: u64 = 0x1000;

/// 每进程内核栈基址（PML4[511]/PDPT[506..=507]，在共享内核空间内）
///
/// LEAD-KSTACK-WINDOW-1: was PDPT[508] (0xFFFF_FFFF_0000_0000), from where the
/// slid region ran into the block and net MMIO windows in PDPT[509].
pub const KSTACK_BASE: u64 = mm::KSTACK_REGION_BASE;

/// 每进程内核栈步长（32KB 栈 + 4KB 守护页 = 36KB）
// ST-K3 FIX (fork double-fault): 16 KiB per-process kernel stacks cannot host
// the Ring-3 process-creation path — `Process::try_new_pcb` alone reserves a
// ~12.4 KiB frame (LLVM stack probes `sub $0x1000,%rsp` ×3 + 0xC0; the on-stack
// `Process` temporary), and the syscall entry + dispatcher + sys_clone +
// sys_fork + create_process frames sit under it. The third probe touched the
// guard page → #PF → the handler could not push onto the dead stack → double
// fault at try_new_pcb+0x36, deterministic (RIP tracked the KASLR slide with
// constant link offset 0x21BF86). Never seen before because every prior
// process creation ran on fat boot-context stacks — no Ring-3 fork/clone had
// ever reached create_process. 32 KiB gives ~2.6× headroom over the measured
// worst frame; the in-place-PCB-construction refactor that removes the class
// is tracked separately in the plan.
pub const KSTACK_STRIDE: u64 = 0x9000;

/// 内核栈页数（32KB = 8 页）
pub(crate) const KSTACK_PAGES: usize = 8;

/// 守护页数
const KSTACK_GUARD_PAGES: usize = 1;

/// GAP-6 F7: `try_new_pcb` still builds the `Process` temporary on the calling
/// kernel stack before `Arc::try_new_in` moves it. Keep that frame bounded to
/// half of one per-task stack so creation keeps headroom under syscall entry,
/// dispatch and the clone/fork frames; a larger PCB must move to in-place
/// construction before this can be raised.
pub const PCB_STACK_BUDGET: usize = KSTACK_PAGES * PAGE_SIZE as usize / 2;
const _: () = assert!(core::mem::size_of::<Process>() <= PCB_STACK_BUDGET);

/// `map_to` can request at most three intermediate frames per 4 KiB leaf.
/// The deliberately conservative per-stack ledger remains tiny and makes all
/// post-admission mapping/rollback bookkeeping allocation-free.
const KSTACK_PT_LEDGER_CAPACITY: usize = KSTACK_PAGES * 3;

struct KernelStackPtRecorder<'a> {
    inner: &'a mut FrameAllocator,
    frames: [Option<PhysFrame<Size4KiB>>; KSTACK_PT_LEDGER_CAPACITY],
    len: usize,
}

impl<'a> KernelStackPtRecorder<'a> {
    fn new(inner: &'a mut FrameAllocator) -> Self {
        Self {
            inner,
            frames: [None; KSTACK_PT_LEDGER_CAPACITY],
            len: 0,
        }
    }

    fn into_record(
        self,
    ) -> (
        [Option<PhysFrame<Size4KiB>>; KSTACK_PT_LEDGER_CAPACITY],
        usize,
    ) {
        (self.frames, self.len)
    }
}

unsafe impl X64FrameAllocator<Size4KiB> for KernelStackPtRecorder<'_> {
    fn allocate_frame(&mut self) -> Option<PhysFrame<Size4KiB>> {
        // Refuse before allocation if the fixed provenance ledger is full.
        // A live but unrecorded table frame would make failure rollback unable
        // to prove ownership.
        if self.len == KSTACK_PT_LEDGER_CAPACITY {
            return None;
        }
        let frame = self.inner.allocate_frame()?;
        self.frames[self.len] = Some(frame);
        self.len += 1;
        Some(frame)
    }
}

/// G.1: Default watchdog timeout for hung-task detection (10 seconds).
///
/// If a task hasn't been scheduled (heartbeat) for this duration, it will
/// trigger the hung_task tracepoint. 10s is a reasonable default that catches
/// true hangs while allowing normal blocking operations.
const WATCHDOG_TIMEOUT_MS: u64 = 10_000;

/// 调度器清理回调类型
///
/// RF178-33 / P1-B: identity is `(pid, generation)`, not PID alone.
/// `cleanup_zombie` detaches the table slot before this fires; a recycled PID
/// may already own a live PCB under the same numeric id. The callback must
/// only purge queue membership for the reaped generation (see
/// `Scheduler::remove_process`).
type SchedulerCleanupCallback = fn(ProcessId, u64);

/// IPC清理回调类型
/// R37-2 FIX (Codex review): Pass both PID and TGID to avoid deadlock.
/// R114-1 FIX: The callback is invoked by `cleanup_zombie()` AFTER detaching the PCB from
/// `PROCESS_TABLE` and releasing the table lock. This avoids deadlocks from IPC/futex cleanup
/// paths that call `thread_group_size()` or `get_process()` (both re-lock `PROCESS_TABLE`).
/// R75-2 FIX: Also pass IPC namespace ID for per-namespace endpoint cleanup.
/// R180-5 FIX: Also pass the reaped process **generation**. The PID slot may already
/// be reused by a successor before Phase 2 runs; callbacks must key identity by
/// `(pid, generation)` (mirrors RF178-33 / P1-B scheduler cleanup).
type IpcCleanupCallback = fn(ProcessId, ProcessId, cap::NamespaceId, u64); // (pid, tgid, ipc_ns_id, generation)

/// Exit-time robust-futex callback. The process subsystem invokes this once
/// after publishing `Zombie`, while the dying task's address space is still
/// retained. The callback receives the generation-bound identity plus the TID
/// as observed in the task's owning PID namespace (captured before teardown
/// detaches that namespace chain), so the userspace owner word can be matched
/// without leaking or guessing a global PID.
pub type RobustFutexCleanupCallback = fn(ProcessId, ProcessId, u64, ProcessId); // (pid, tgid, generation, owner_tid)

/// R180-19: identity-bound token for a pre-staged scheduler admission.
///
/// The scheduler inserts the child into a fallible ready-queue slot while the
/// child is still `Provisioning`.  Fork/clone then complete every remaining
/// fallible operation and consume the token to publish `Ready` without any heap
/// growth.  `(pid, generation)` prevents cancellation or commit from touching a
/// recycled PID, while `cpu_id + priority` identify the exact reserved bucket.
/// The pinned Arc lets COMMIT publish the exact PCB without rediscovering it
/// under a ready-queue lock after the transaction's point of no return.
pub struct SchedulerAddToken {
    pub cpu_id: usize,
    pub priority: Priority,
    pub pid: ProcessId,
    pub generation: u64,
    pub process: ProcessArc,
}

/// Recoverable scheduler-admission failures.  They are deliberately coarse:
/// callers fail the process-creation transaction before publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerAddError {
    Unavailable,
    NoMemory,
    NoEligibleCpu,
    InvalidState,
}

pub type SchedulerReserveCallback = fn(ProcessArc) -> Result<SchedulerAddToken, SchedulerAddError>;
pub type SchedulerCommitCallback = fn(SchedulerAddToken);
pub type SchedulerCancelCallback = fn(SchedulerAddToken);

#[derive(Clone, Copy)]
struct SchedulerAdmissionCallbacks {
    reserve: SchedulerReserveCallback,
    commit: SchedulerCommitCallback,
    cancel: SchedulerCancelCallback,
}

/// RAII ownership of one exact scheduler queue slot.
///
/// Dropping an uncommitted permit removes the non-runnable placeholder without
/// allocation.  `commit` is intentionally infallible: the queue entry and all
/// of its backing capacity already exist.
pub struct SchedulerAddPermit {
    token: Option<SchedulerAddToken>,
    commit: SchedulerCommitCallback,
    cancel: SchedulerCancelCallback,
    armed: bool,
}

impl SchedulerAddPermit {
    #[inline]
    pub fn commit(mut self) {
        let token = self
            .token
            .take()
            .expect("scheduler admission permit consumed twice");
        (self.commit)(token);
        self.armed = false;
    }
}

impl Drop for SchedulerAddPermit {
    fn drop(&mut self) {
        if self.armed {
            let token = self
                .token
                .take()
                .expect("armed scheduler admission permit lost its token");
            (self.cancel)(token);
        }
    }
}

/// Futex 唤醒回调类型
///
/// 线程退出时调用，唤醒等待在 clear_child_tid 地址上的进程
/// 参数: (tgid, uaddr, max_wake_count) -> 实际唤醒数量
pub type FutexWakeCallback = fn(ProcessId, usize, usize) -> usize;

/// GAP-5 futex parity (review F7): drop the futex buckets of an address space
/// whose image exec replaced. Parameter: the space id (the `mm` object's
/// address). Returns how many buckets still had waiters and were kept.
pub type FutexExecCallback = fn(usize) -> usize;

/// E.5 Cpuset: Callback for task joining a cpuset
///
/// Called when a new process is created (fork/clone) to update cpuset task count.
/// Parameter: cpuset_id (u32)
pub type CpusetTaskJoinedCallback = fn(u32);

/// E.5 Cpuset: Callback for task leaving a cpuset
///
/// Called when a process exits to update cpuset task count.
/// Parameter: cpuset_id (u32)
pub type CpusetTaskLeftCallback = fn(u32);

/// H.3 KPTI: Callback to update per-CPU GS-addressable CR3 pair
///
/// Called during context switch to keep the syscall entry/exit assembly's
/// GS-relative CR3 values in sync with the loaded address space.
/// Parameters: (user_cr3, kernel_cr3) — physical addresses.
///
/// When KPTI is disabled, both values are the same (causing the cmp/je
/// skip pattern in syscall_entry_stub to bypass the CR3 switch entirely).
pub type KptiCr3UpdateCallback = fn(u64, u64);

/// N2.1: 最大文件描述符数量（每进程，提升至 Linux 默认软上限 / FD_SETSIZE = 1024）
pub const MAX_FD: i32 = 1024;
const FD_RESERVATION_WORDS: usize = (MAX_FD as usize + 63) / 64;

/// Linux mutable open-file-description status bits supported by this kernel.
pub const FILE_STATUS_APPEND: u32 = 0x400;
pub const FILE_STATUS_NONBLOCK: u32 = 0x800;
pub const FILE_STATUS_MUTABLE: u32 = FILE_STATUS_APPEND | FILE_STATUS_NONBLOCK;

/// F_SETFL ignores access/creation bits, but must not pretend to enable SIGIO.
pub fn mutable_file_status_bits(flags: u32) -> Result<u32, SyscallError> {
    const O_ASYNC: u32 = 0x2000;
    if flags & O_ASYNC != 0 {
        return Err(SyscallError::EOPNOTSUPP);
    }
    Ok(flags & FILE_STATUS_MUTABLE)
}

/// The single physical input queue has one boot-selected owner: the Ring-0
/// shell when enabled, otherwise the global init thread group. Inherited or
/// reopened descriptors do not transfer input ownership. A foreground/TTY
/// handoff requires a separate explicit protocol; it is not implemented here.
fn console_owner_allows(shell_enabled: bool, tgid: Option<ProcessId>) -> bool {
    !shell_enabled && tgid == Some(1)
}

/// Called outside PCB and keyboard locks by both standard-fd and VFS paths.
pub fn console_input_allowed() -> bool {
    let tgid = current_pid()
        .and_then(get_process)
        .map(|proc| proc.lock().tgid);
    let ring0_debug_shell_owns_console =
        compliance::policy().debug_interfaces_enabled && !cfg!(feature = "busybox_gate");
    console_owner_allows(ring0_debug_shell_owns_console, tgid)
}

#[cfg(test)]
#[test]
fn audit_20261031_console_has_exactly_one_input_owner() {
    for tgid in [None, Some(1), Some(2), Some(65535)] {
        assert!(!console_owner_allows(true, tgid));
        assert_eq!(console_owner_allows(false, tgid), tgid == Some(1));
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ConsoleFile {
    pub(crate) readable: bool,
}

impl FileOps for ConsoleFile {
    fn status_flags(&self) -> Result<u32, SyscallError> {
        Ok(if self.readable { 0 } else { 1 })
    }

    fn clone_box(&self) -> Result<FileDescriptor, ()> {
        FileDescriptor::try_new(*self, HeapClass::CoreProcess)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn type_name(&self) -> &'static str {
        "ConsoleFile"
    }

    fn try_seek_fast(&self, _offset: i64, _whence: i32) -> Option<Result<u64, SyscallError>> {
        Some(Err(SyscallError::ESPIPE))
    }

    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        Some(self.stat())
    }

    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Ok(VfsStat {
            dev: 0,
            ino: 4,
            nlink: 1,
            mode: 0o020666,
            uid: 0,
            gid: 0,
            pad0: 0,
            rdev: 0x501,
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
}

/// 文件操作 trait
///
/// 定义文件描述符必须实现的操作，支持：
/// - 克隆（用于 fork）
/// - 向下转型（用于类型特定操作）
/// - 调试输出
///
/// 由于循环依赖限制，kernel_core 定义此 trait，具体类型（如 PipeHandle）
/// 在各自的 crate（如 ipc）中实现。
pub trait FileOps: Send + Sync {
    /// Current access/status flags for F_GETFL. Namespace descriptors are
    /// read-only; mutable file, pipe and socket descriptions override this.
    fn status_flags(&self) -> Result<u32, SyscallError> {
        Ok(0)
    }

    /// Update shared description status without allocation or blocking I/O.
    /// CLOEXEC stays exclusively in the descriptor table. Unsupported kinds
    /// reject mutable status instead of reporting a successful no-op.
    fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
        if mutable_file_status_bits(flags)? != 0 {
            return Err(SyscallError::EOPNOTSUPP);
        }
        Ok(())
    }

    /// Fallibly clone this file descriptor (used by fork/dup).
    ///
    /// An infallible clone API could abort the kernel when descriptor storage
    /// or admission is exhausted.  Callers propagate `Err(())` as a normal
    /// rollback/`ENOMEM` path instead.
    fn clone_box(&self) -> Result<FileDescriptor, ()>;

    /// Compatibility alias for callers that use the explicit fallible name.
    fn try_clone_box(&self) -> Result<FileDescriptor, ()> {
        self.clone_box()
    }

    /// 获取 Any 引用用于向下转型
    fn as_any(&self) -> &dyn Any;

    /// 获取 Any 可变引用用于向下转型（U.S2 SLICE-3B: set_cap_id after VFS returns）
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// 获取类型名称（用于调试）
    fn type_name(&self) -> &'static str;

    /// U.S3-B: report the CapId this fd carries, if any, so the generic fd
    /// lifecycle paths (`remove_fd`, dup increment, exec-cloexec drain, process
    /// exit) can decrement its refcount and revoke-at-0 WITHOUT downcasting to
    /// each concrete type.
    ///
    /// Default `None` = this fd kind carries no capability (namespace fds:
    /// mount/ipc/net/user — they refcount the namespace object itself, not a
    /// CapEntry). A cap-BEARING implementor (`SocketFile`, `PipeHandle` since
    /// U.S2 SLICE-3; file fds in SLICE-3B) MUST override this AND have a
    /// structural self-test asserting the override — a new default-bearing
    /// trait method silently makes the specialized path dead for any
    /// implementor that forgot to override it (the dev-v35 missing-override
    /// class; see `run_fileops_cap_id_self_test` +
    /// `run_pipe_cap_id_self_test`).
    ///
    /// # Drop / refcount contract (U.S2-SLICE-3, CRITICAL-7)
    ///
    /// A cap-bearing implementor's `Drop` MUST NOT touch any cap_table: cap
    /// refcount decrement is the exclusive responsibility of the fd REMOVAL
    /// path (`remove_fd` → `decrement_fd_cap` funnel and its exec/exit
    /// siblings). Drop MAY close the underlying resource (pipe end, socket).
    /// A Drop-side decrement would double-decrement every removed fd (funnel
    /// once, Drop again → underflow/premature revoke of a still-referenced
    /// cap). The R155-3/R170-6 drop-outside-lock discipline additionally keeps
    /// those resource-close side effects (wake_all) off the Process lock.
    ///
    /// # Transient clones and cap lifetime (U.S2-SLICE-3, CRITICAL-10)
    ///
    /// `clone_box()` copies are refcount-PURE (U.S3-A2) and carry the SAME
    /// CapId. The I/O paths (fd_read/fd_write callbacks) clone the handle and
    /// drop the Process lock before blocking I/O (R41-3); such transient
    /// clones do NOT extend cap lifetime. If another task drives the cap's
    /// refcount to 0 mid-I/O (last close → revoke), the in-flight clone's
    /// cap_id points to a REVOKED CapId. That is benign today (I/O paths do
    /// not consult cap rights); any future rights-checking I/O path must
    /// tolerate `InvalidCapId` (generation mismatch) and map it to EBADF
    /// ("fd closed during I/O"), never panic.
    fn cap_id(&self) -> Option<cap::CapId> {
        None
    }

    /// U.S2 SLICE-3B: Set the CapId for this file descriptor.
    ///
    /// Called by syscall layer after allocating a capability but before installing
    /// the fd. Only implemented by cap-bearing types (FileHandle for regular files,
    /// PipeHandle for pipes, SocketFile for sockets). The default no-op is for
    /// non-cap-bearing types (namespace fds, special files).
    ///
    /// # Contract
    ///
    /// - Must be called exactly once per fd, immediately after cap allocation
    /// - Must store the cap_id so that subsequent cap_id() calls return Some(id)
    /// - Must use interior mutability (OnceCell or similar) since this is &self
    /// - Must panic if called twice (OnceCell::set returns Err on second call)
    ///
    /// The default no-op silently ignores the cap_id, which is correct for types
    /// that don't carry capabilities (they never call this method).
    fn set_cap_id(&self, _id: cap::CapId) {
        // Default: no-op for non-cap-bearing types
    }

    /// N4.1 (`SCM_RIGHTS`): clone this descriptor for cross-process transfer with
    /// an unbound (`None`) capability slot so the receiving process can mint and
    /// attach its own `CapId` via [`FileOps::set_cap_id`].
    ///
    /// Default delegates to [`FileOps::try_clone_box`], which is exact for
    /// non-cap-bearing descriptors (`ConsoleFile`, namespace fds). Every
    /// cap-bearing implementor (`FileHandle`, `PipeHandle`, `SocketFile`,
    /// `UnixSocketFile`) MUST override this so a sender's `CapId` is never
    /// leaked into a receiver's `CapTable`.
    fn try_clone_detached_for_transfer(&self) -> Result<FileDescriptor, ()> {
        self.try_clone_box()
    }

    /// R41-1 FIX: 获取文件状态信息（用于 fstat）
    ///
    /// 默认返回 EBADF，子类型应覆盖此方法返回正确的元数据。
    /// FileHandle、Ext2File 应返回 inode 元数据，
    /// PipeHandle 应返回 S_IFIFO 模式。
    fn stat(&self) -> Result<VfsStat, SyscallError> {
        Err(SyscallError::EBADF)
    }

    /// Optional lock-order-safe inline `fstat` fast path callable while holding
    /// the caller's `Process` lock (zero `Box` clone, zero `Arc` traffic).
    ///
    /// Implementors MUST ONLY return `Some(...)` when computing the metadata
    /// NEVER acquires `PROCESS_TABLE`, any `Process` lock, or any blocking/I/O
    /// lock (e.g. constant metadata or pure in-memory leaf `RamFsInode` under
    /// `lsm::is_permissive_noop()`). Returning `None` falls back to cloning the
    /// descriptor and calling `stat()` outside the `Process` lock (preserving
    /// R131-4 lock ordering for procfs/ext2/enforcing-LSM paths).
    fn try_stat_fast(&self) -> Option<Result<VfsStat, SyscallError>> {
        None
    }

    /// M0-6 poll/select: classify this fd for a non-consuming readiness probe.
    ///
    /// Called under the Process lock by the poll/select classify pass; the returned
    /// `PollArm` is then probed OUTSIDE the lock. Because `kernel_core` cannot
    /// downcast the concrete types living in the `ipc`/`vfs` crates (they depend on
    /// `kernel_core`, not the reverse), each implementor overrides this instead of a
    /// central downcast — the same cycle-avoiding pattern as `FD_READ_CALLBACK`.
    ///
    /// The default is `AlwaysReady` (Linux DEFAULT_POLLMASK: a fd kind with no
    /// blocking read/write always reports readable+writable). Regular files
    /// (`FileHandle`/`Ext2File`) and namespace fds keep the default. Console
    /// devices override this with a non-consuming, owner-checked probe.
    fn poll_arm(&self) -> crate::poll::PollArm {
        crate::poll::PollArm::AlwaysReady
    }

    /// Acquire a zero-allocation direct I/O handle under `Process` lock for
    /// single-lock `sys_read`/`sys_write`/`sys_pread64`/`sys_pwrite64` dispatch
    /// (invoked and dropped strictly outside `Process` lock). Default returns
    /// `None`, falling back to registered callbacks.
    fn direct_rw_arm(&self) -> Option<crate::poll::OwnedDirectRw> {
        None
    }

    /// Lock-order-safe fast `lseek` under `Process` lock for leaf-only modes
    /// (`SEEK_SET`/`SEEK_CUR` or immediate `ESPIPE`), returning `None` when
    /// inode/VFS locks are required (`SEEK_END`) so `sys_lseek` drops `Process`
    /// lock first (preserving `R130-2`).
    fn try_seek_fast(&self, _offset: i64, _whence: i32) -> Option<Result<u64, SyscallError>> {
        None
    }

    /// Lock-order-safe fast `fsync`/`fdatasync` under `Process` lock for
    /// descriptors whose durability barrier is a guaranteed infallible no-op
    /// (e.g., non-`O_PATH` `RamFs` files) or immediate `EBADF` (`O_PATH`).
    /// Returns `None` for persistent/device-backed descriptors so the caller
    /// drops `Process` lock before issuing the VFS/block barrier.
    fn try_fsync_fast(&self) -> Option<Result<(), SyscallError>> {
        None
    }

    /// N3.2b: Acquire a regular-file backing handle for `mmap(2)`.
    ///
    /// Called OUTSIDE `Process` lock on a cloned `FileDescriptor` so inode stat,
    /// LSM checks, and fallible Arc allocation never execute under PCB lock.
    /// Non-mappable descriptor kinds (pipes, sockets, namespaces, devices) fail
    /// closed with `ENODEV`.
    fn mmap_backing(&self, require_write: bool) -> Result<Arc<dyn MmapFileBacking>, SyscallError> {
        let _ = require_write;
        Err(SyscallError::ENODEV)
    }

    /// N4.4: Query file seals (`fcntl(F_GET_SEALS)`). Non-memfd descriptors return `EINVAL`.
    fn fcntl_get_seals(&self) -> Result<u32, SyscallError> {
        Err(SyscallError::EINVAL)
    }

    /// N4.4: Add file seals (`fcntl(F_ADD_SEALS)`). Non-memfd descriptors return `EINVAL`.
    fn fcntl_add_seals(&self, _seals: u32) -> Result<(), SyscallError> {
        Err(SyscallError::EINVAL)
    }

    /// Return the underlying pipe ID if this descriptor is a pipe endpoint.
    fn pipe_id(&self) -> Option<u64> {
        None
    }

    /// Return `Some(true)` for a pipe read end, `Some(false)` for a pipe write
    /// end, or `None` for non-pipe descriptors.
    fn pipe_is_read_end(&self) -> Option<bool> {
        None
    }

    /// Read from a pipe read end with an optional per-call `SPLICE_F_NONBLOCK`
    /// override (does not mutate shared `O_NONBLOCK`).
    fn pipe_read_opt_nonblock(
        &self,
        _dst: &mut [u8],
        _force_nonblock: bool,
    ) -> Result<usize, SyscallError> {
        Err(SyscallError::EINVAL)
    }

    /// Write to a pipe write end with an optional per-call `SPLICE_F_NONBLOCK`
    /// override (does not mutate shared `O_NONBLOCK`).
    fn pipe_write_opt_nonblock(
        &self,
        _src: &[u8],
        _force_nonblock: bool,
    ) -> Result<usize, SyscallError> {
        Err(SyscallError::EINVAL)
    }

    /// Non-consuming peek from a pipe read end (used by `tee(2)`).
    fn pipe_peek(&self, _dst: &mut [u8], _force_nonblock: bool) -> Result<usize, SyscallError> {
        Err(SyscallError::EINVAL)
    }

    /// Non-atomic partial write to a pipe write end (used by `splice(2)`/`tee(2)`
    /// so partial free space `< PIPE_BUF` transfers immediately instead of
    /// returning false `EAGAIN` or deadlocking).
    fn pipe_write_partial_opt_nonblock(
        &self,
        _src: &[u8],
        _force_nonblock: bool,
    ) -> Result<usize, SyscallError> {
        Err(SyscallError::EINVAL)
    }

    /// Transactional pipe read with partial commit: peeks into `buf`, invokes
    /// `consume(&buf[..n]) -> Result<actually_consumed, SyscallError>`, and
    /// consumes ONLY `actually_consumed` bytes (0 on `Err`, eliminating data
    /// loss in `splice(2)` and `vmsplice(2)`).
    fn pipe_read_with_partial_commit_opt_nonblock(
        &self,
        _buf: &mut [u8],
        _force_nonblock: bool,
        _consume: &mut dyn FnMut(&[u8]) -> Result<usize, SyscallError>,
    ) -> Result<usize, SyscallError> {
        Err(SyscallError::EINVAL)
    }

    /// Snapshot of currently available free write bytes in a pipe ring buffer
    /// (used to bound socket-to-pipe splice reads).
    fn pipe_available_write_space(&self) -> usize {
        0
    }
}

/// N3.2b/N3.2c: Regular-file backing interface stored in `MmState::file_regions`.
///
/// Decouples `kernel_core` from `vfs` (avoiding crate cycles) while anchoring
/// the underlying inode and filesystem lifetime even after the original fd is
/// closed.
pub trait MmapFileBacking: Send + Sync {
    /// Read bytes starting at `offset` into `buf` without moving any fd cursor.
    /// Returns the number of bytes read (`0` at or beyond EOF).
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, SyscallError>;

    /// Query current file size in bytes (may refresh cached size snapshot).
    fn file_size(&self) -> Result<u64, SyscallError>;

    /// Return `(fs_id, ino)` for `/proc/[pid]/maps` and identity checks.
    fn dev_ino(&self) -> (u64, u64);

    /// Lock-free / IRQ-safe cached file size snapshot for `#PF` SIGBUS checks.
    fn try_file_size(&self) -> Option<u64> {
        None
    }

    /// N3.2c: Whether the originating file descriptor permitted writes (`O_RDWR`).
    fn is_writable(&self) -> bool {
        false
    }

    /// Wave 4: Whether the backing mount allows executable mappings (`false` on `MS_NOEXEC`).
    fn allows_exec(&self) -> bool {
        true
    }

    /// N3.2c: Load or fetch the shared `PageCacheEntry` backing `page_index`.
    fn get_or_load_page(&self, page_index: u64) -> Result<Arc<mm::PageCacheEntry>, SyscallError> {
        let _ = page_index;
        Err(SyscallError::EOPNOTSUPP)
    }

    /// N3.2c: Flush modified bytes from a shared `PageCacheEntry` back to the
    /// backing inode without extending the file past its current EOF.
    fn sync_page(
        &self,
        page_index: u64,
        page: &mm::PageCacheEntry,
        sync_to_disk: bool,
    ) -> Result<(), SyscallError> {
        let _ = (page_index, page, sync_to_disk);
        Ok(())
    }

    /// N3.2c: Durably flush backing file data & metadata (`msync(MS_SYNC)`).
    fn sync_file(&self) -> Result<(), SyscallError> {
        Ok(())
    }

    /// N3.2c: Notify backing inode when a `MAP_SHARED` mapping attaches/detaches.
    fn on_shared_mmap_attach(&self) {}
    fn on_shared_mmap_detach(&self) {}

    /// N4.4: Fallible `MAP_SHARED` attach enforcing memfd write seals atomically.
    fn try_on_shared_mmap_attach(&self, writable: bool) -> Result<(), SyscallError> {
        let _ = writable;
        self.on_shared_mmap_attach();
        Ok(())
    }

    /// N4.4: Upgrade an existing read-only `MAP_SHARED` mapping to writable,
    /// checking memfd write seals atomically against concurrent `F_ADD_SEALS`.
    fn try_on_shared_mmap_upgrade_writable(&self) -> Result<(), SyscallError> {
        Ok(())
    }

    /// N4.4: Detach a `MAP_SHARED` mapping with its recorded writability state.
    fn on_shared_mmap_detach_with_mode(&self, writable: bool) {
        let _ = writable;
        self.on_shared_mmap_detach();
    }

    /// N4.4: Roll back a writable upgrade performed by `try_on_shared_mmap_upgrade_writable`
    /// if a multi-VMA `mprotect` fails on a subsequent region.
    fn rollback_shared_mmap_writable(&self) {}
}

/// N3.2c: Pinned `PageCacheEntry` slots owned by a `MAP_SHARED` file mapping.
///
/// Each `Some(entry)` slot carries one `PAGE_REF_COUNT` owner pin acquired via
/// `acquire_external_shared_pair` alongside the initial PTE mapping reference.
/// Shared across `fork()` and VMA boundary splits via `Arc<SharedFilePages>`,
/// and ALWAYS dropped outside `Process`/`MmState`/`PT_LOCK` AFTER every PTE
/// referencing these frames has been unmapped. On final drop:
/// 1. Flushes writable pages back to the backing inode so `munmap` / `exit`
///    never lose `MAP_SHARED` writes even without an explicit `msync(2)`.
/// 2. Releases each slot's `PAGE_REF_COUNT` owner pin (never freeing the frame,
///    since `PageCacheEntry::Drop` owns the physical frame).
/// 3. Drops the `Arc<PageCacheEntry>` references so `PAGE_CACHE` can reclaim
///    clean entries once no other mapping pins them.
pub struct SharedFilePages {
    pub backing: Arc<dyn MmapFileBacking>,
    pub writable: AtomicBool,
    writable_upgrade_lock: spin::Mutex<()>,
    pub base_file_page: u64,
    pub pages: Vec<Option<Arc<mm::PageCacheEntry>>>,
}

impl SharedFilePages {
    pub fn try_new(
        backing: Arc<dyn MmapFileBacking>,
        writable: bool,
        base_file_page: u64,
        page_count: usize,
    ) -> Result<Self, SyscallError> {
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(page_count)
            .map_err(|_| SyscallError::ENOMEM)?;
        pages.resize(page_count, None);
        backing.try_on_shared_mmap_attach(writable)?;
        Ok(Self {
            backing,
            writable: AtomicBool::new(writable),
            writable_upgrade_lock: spin::Mutex::new(()),
            base_file_page,
            pages,
        })
    }

    /// N3.2c / N4.4: Upgrade a read-only `MAP_SHARED` mapping on an `O_RDWR` fd to
    /// writable after `mprotect(..., PROT_WRITE)`, enforcing memfd write seals
    /// atomically and pinning pages dirty in LRU.
    ///
    /// Returns `Ok(true)` if this call transitioned the mapping from read-only to
    /// writable (so callers can roll back on multi-VMA failure), or `Ok(false)` if
    /// it was already writable.
    pub fn try_mark_writable(&self) -> Result<bool, SyscallError> {
        let mut transitioned = false;
        if !self.writable.load(Ordering::Acquire) {
            let _guard = self.writable_upgrade_lock.lock();
            if !self.writable.load(Ordering::Acquire) {
                self.backing.try_on_shared_mmap_upgrade_writable()?;
                self.writable.store(true, Ordering::Release);
                transitioned = true;
            }
        }
        for slot in &self.pages {
            if let Some(ref page) = slot {
                mm::PAGE_CACHE.mark_dirty(page);
            }
        }
        Ok(transitioned)
    }

    /// N4.4: Roll back a `RO -> RW` transition from [`Self::try_mark_writable`]
    /// when a subsequent VMA in the same `mprotect` call fails validation.
    pub fn rollback_writable(&self) {
        let _guard = self.writable_upgrade_lock.lock();
        if self.writable.swap(false, Ordering::AcqRel) {
            self.backing.rollback_shared_mmap_writable();
        }
    }

    /// Sync all resident pages intersecting `[file_page_start, file_page_end)`.
    pub fn sync_range(
        &self,
        file_page_start: u64,
        file_page_end: u64,
        sync_to_disk: bool,
    ) -> Result<(), SyscallError> {
        if !self.writable.load(Ordering::Acquire) {
            return Ok(());
        }
        let region_start = self.base_file_page;
        let region_end = region_start.saturating_add(self.pages.len() as u64);
        let from = file_page_start.max(region_start);
        let to = file_page_end.min(region_end);
        for page_idx in from..to {
            let slot_idx = (page_idx - region_start) as usize;
            if let Some(ref page) = self.pages[slot_idx] {
                self.backing.sync_page(page_idx, page, sync_to_disk)?;
            }
        }
        Ok(())
    }
}

impl Drop for SharedFilePages {
    fn drop(&mut self) {
        let was_writable = self.writable.load(Ordering::Acquire);
        if was_writable {
            for (idx, slot) in self.pages.iter().enumerate() {
                if let Some(ref page) = slot {
                    let page_idx = self.base_file_page.saturating_add(idx as u64);
                    let _ = self.backing.sync_page(page_idx, page, false);
                }
            }
        }
        for slot in self.pages.drain(..) {
            if let Some(page) = slot {
                let phys_addr = page.physical_address() as usize;
                let _ = crate::fork::PAGE_REF_COUNT.release(phys_addr);
                drop(page);
            }
        }
        self.backing.on_shared_mmap_detach_with_mode(was_writable);
    }
}

/// N3.2b/N3.2c: Metadata for one file-backed VMA entry in `MmState::file_regions`.
#[derive(Clone)]
pub struct FileMmapRegion {
    /// Backing regular-file inode + filesystem lifetime anchor.
    pub backing: Arc<dyn MmapFileBacking>,
    /// Page-aligned byte offset into the backing file at this VMA's start.
    pub file_offset: u64,
    /// Page-aligned byte length of this VMA.
    pub len: usize,
    /// `true` for `MAP_SHARED` (N3.2c), `false` for `MAP_PRIVATE` (N3.2b).
    pub shared: bool,
    /// File size snapshot captured when the VMA was mapped/populated.
    pub mapped_eof: u64,
    /// N3.2c: Pinned `PageCacheEntry` backing slots for `MAP_SHARED` file VMAs.
    pub shared_pages: Option<Arc<SharedFilePages>>,
}

impl core::fmt::Debug for FileMmapRegion {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let (dev, ino) = self.backing.dev_ino();
        f.debug_struct("FileMmapRegion")
            .field("dev", &dev)
            .field("ino", &ino)
            .field("file_offset", &self.file_offset)
            .field("len", &self.len)
            .field("shared", &self.shared)
            .field("mapped_eof", &self.mapped_eof)
            .field("has_shared_pages", &self.shared_pages.is_some())
            .finish()
    }
}

impl core::fmt::Debug for dyn FileOps {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "FileOps({})", self.type_name())
    }
}

/// 文件描述符类型
/// Detached, admitted backing for one concrete file-operations value.
///
/// RF180-37: the allocation and its lifetime charge are acquired before the
const INLINE_FD_WORDS: usize = 5;
const INLINE_FD_SIZE: usize = INLINE_FD_WORDS * core::mem::size_of::<u64>();
const INLINE_FD_ALIGN: usize = core::mem::align_of::<u64>();

#[inline]
const fn fd_fits_inline<T: FileOps + 'static>() -> bool {
    core::mem::size_of::<T>() <= INLINE_FD_SIZE && core::mem::align_of::<T>() <= INLINE_FD_ALIGN
}

/// Static vtable for inline small-buffer-optimized [`FileDescriptor`] values.
///
/// Avoids heap allocation, slab locking, and per-descriptor `HeapCharge`
/// overhead for small `FileOps` handles (`ConsoleFile`, `PipeHandle`,
/// `SocketFile`, namespace descriptors). Storage inside `FilesTable.fd_table`
/// is already admitted under `HeapClass::CoreProcess` via `AdmittedMap`.
struct InlineFileOpsVtable {
    as_ref: unsafe fn(*const u8) -> *const (dyn FileOps + 'static),
    as_mut: unsafe fn(*mut u8) -> *mut (dyn FileOps + 'static),
    drop_in_place: unsafe fn(*mut u8),
    size: usize,
    align: usize,
}

impl InlineFileOpsVtable {
    #[inline]
    const fn for_type<T: FileOps + 'static>() -> &'static Self {
        unsafe fn as_ref_impl<T: FileOps + 'static>(
            ptr: *const u8,
        ) -> *const (dyn FileOps + 'static) {
            let r: &T = &*ptr.cast::<T>();
            let dyn_ref: &(dyn FileOps + 'static) = r;
            dyn_ref as *const (dyn FileOps + 'static)
        }
        unsafe fn as_mut_impl<T: FileOps + 'static>(ptr: *mut u8) -> *mut (dyn FileOps + 'static) {
            let r: &mut T = &mut *ptr.cast::<T>();
            let dyn_mut: &mut (dyn FileOps + 'static) = r;
            dyn_mut as *mut (dyn FileOps + 'static)
        }
        unsafe fn drop_impl<T: FileOps + 'static>(ptr: *mut u8) {
            core::ptr::drop_in_place(ptr.cast::<T>());
        }
        &Self {
            as_ref: as_ref_impl::<T>,
            as_mut: as_mut_impl::<T>,
            drop_in_place: drop_impl::<T>,
            size: core::mem::size_of::<T>(),
            align: core::mem::align_of::<T>(),
        }
    }
}

// ============================================================================
// Bounded per-CPU boxed FileDescriptor backing recycle pool (Round 7)
// ============================================================================

const FD_BOX_POOL_CAP: usize = 8;
const FD_BOX_POOL_GLOBAL_CAP: usize = 32;

struct RecycledFdBox {
    ptr: core::ptr::NonNull<u8>,
    size: usize,
    align: usize,
    class: HeapClass,
    charge: Option<HeapCharge>,
}

// SAFETY: `ptr` owns a uniquely-allocated raw heap block whose payload has been
// dropped; `charge` is `Send`.
unsafe impl Send for RecycledFdBox {}

impl RecycledFdBox {
    #[inline]
    fn owner_key(&self) -> usize {
        self.charge.as_ref().map_or(0, HeapCharge::owner_key)
    }

    #[inline]
    fn into_raw(mut self) -> (core::ptr::NonNull<u8>, HeapCharge) {
        let ptr = self.ptr;
        let charge = self.charge.take().expect("recycled fd box missing charge");
        core::mem::forget(self);
        (ptr, charge)
    }
}

impl Drop for RecycledFdBox {
    fn drop(&mut self) {
        if let Some(charge) = self.charge.take() {
            // RF180-37: deallocate physical heap memory strictly BEFORE
            // releasing its lifetime admission charge.
            if self.size > 0 {
                unsafe {
                    let layout =
                        core::alloc::Layout::from_size_align_unchecked(self.size, self.align);
                    alloc::alloc::dealloc(self.ptr.as_ptr(), layout);
                }
            }
            drop(charge);
        }
    }
}

#[repr(align(64))]
struct PerCpuFdBoxPool {
    count: AtomicUsize,
    entries: Mutex<[Option<RecycledFdBox>; FD_BOX_POOL_CAP]>,
}

impl PerCpuFdBoxPool {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            entries: Mutex::new([const { None }; FD_BOX_POOL_CAP]),
        }
    }
}

static FD_BOX_POOLS: [PerCpuFdBoxPool; crate::MAX_CPUS] =
    [const { PerCpuFdBoxPool::new() }; crate::MAX_CPUS];
static FD_BOX_POOL_TOTAL: AtomicUsize = AtomicUsize::new(0);
static FD_BOX_POOL_RECLAIM_REG: spin::Once<()> = spin::Once::new();

#[inline]
fn fd_box_pool_cpu_idx() -> usize {
    #[cfg(target_os = "none")]
    {
        crate::current_cpu_id().min(crate::MAX_CPUS - 1)
    }
    #[cfg(not(target_os = "none"))]
    {
        0
    }
}

fn drain_all_recycled_fd_boxes() -> usize {
    if FD_BOX_POOL_TOTAL.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut reclaimed = 0usize;
    for slot in &FD_BOX_POOLS {
        if slot.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut drained: [Option<RecycledFdBox>; FD_BOX_POOL_CAP] =
            [const { None }; FD_BOX_POOL_CAP];
        let mut local_count = 0usize;
        if let Some(mut entries) = slot.entries.try_lock() {
            for entry in entries.iter_mut() {
                if let Some(item) = entry.take() {
                    drained[local_count] = Some(item);
                    local_count += 1;
                }
            }
            if local_count != 0 {
                slot.count.fetch_sub(local_count, Ordering::AcqRel);
                FD_BOX_POOL_TOTAL.fetch_sub(local_count, Ordering::AcqRel);
            }
        }
        for item in drained.iter_mut().take(local_count) {
            drop(item.take());
            reclaimed += 1;
        }
    }
    reclaimed
}

fn drain_recycled_fd_boxes_for_owner(owner_key: usize) -> usize {
    if owner_key == 0 || FD_BOX_POOL_TOTAL.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut reclaimed = 0usize;
    for slot in &FD_BOX_POOLS {
        if slot.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut drained: [Option<RecycledFdBox>; FD_BOX_POOL_CAP] =
            [const { None }; FD_BOX_POOL_CAP];
        let mut local_count = 0usize;
        {
            let mut entries = slot.entries.lock();
            for entry in entries.iter_mut() {
                let matches = entry.as_ref().is_some_and(|b| b.owner_key() == owner_key);
                if matches {
                    if let Some(item) = entry.take() {
                        drained[local_count] = Some(item);
                        local_count += 1;
                    }
                }
            }
            if local_count != 0 {
                slot.count.fetch_sub(local_count, Ordering::AcqRel);
                FD_BOX_POOL_TOTAL.fetch_sub(local_count, Ordering::AcqRel);
            }
        }
        for item in drained.iter_mut().take(local_count) {
            drop(item.take());
            reclaimed += 1;
        }
    }
    reclaimed
}

fn try_pop_recycled_fd_box(
    size: usize,
    align: usize,
    class: HeapClass,
    owner_key: usize,
) -> Option<(core::ptr::NonNull<u8>, HeapCharge)> {
    if owner_key == 0 || size == 0 || FD_BOX_POOL_TOTAL.load(Ordering::Acquire) == 0 {
        return None;
    }
    let slot = &FD_BOX_POOLS[fd_box_pool_cpu_idx()];
    if slot.count.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mut entries = slot.entries.try_lock()?;
    for entry in entries.iter_mut() {
        let matches = entry.as_ref().is_some_and(|b| {
            b.size == size && b.align == align && b.class == class && b.owner_key() == owner_key
        });
        if matches {
            if let Some(item) = entry.take() {
                slot.count.fetch_sub(1, Ordering::AcqRel);
                FD_BOX_POOL_TOTAL.fetch_sub(1, Ordering::AcqRel);
                return Some(item.into_raw());
            }
        }
    }
    None
}

fn try_push_recycled_fd_box(
    ptr: core::ptr::NonNull<u8>,
    size: usize,
    align: usize,
    class: HeapClass,
    charge: HeapCharge,
) {
    let owner_key = charge.owner_key();
    let boxed = RecycledFdBox {
        ptr,
        size,
        align,
        class,
        charge: Some(charge),
    };
    if size == 0 || owner_key == 0 || mm::heap_admission::current_owner_key() != owner_key {
        drop(boxed);
        return;
    }
    let mut cur = FD_BOX_POOL_TOTAL.load(Ordering::Acquire);
    loop {
        if cur >= FD_BOX_POOL_GLOBAL_CAP {
            drop(boxed);
            return;
        }
        match FD_BOX_POOL_TOTAL.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    FD_BOX_POOL_RECLAIM_REG.call_once(|| {
        mm::heap_admission::register_cache_reclaim_callback(drain_all_recycled_fd_boxes);
        mm::heap_admission::register_owner_cache_drain_callback(drain_recycled_fd_boxes_for_owner);
    });
    let slot = &FD_BOX_POOLS[fd_box_pool_cpu_idx()];
    if let Some(mut entries) = slot.entries.try_lock() {
        for entry in entries.iter_mut() {
            if entry.is_none() {
                *entry = Some(boxed);
                // lint-fetch-add: allow (bounded per-CPU fd box pool count <= FD_BOX_POOL_CAP)
                slot.count.fetch_add(1, Ordering::AcqRel);
                return;
            }
        }
    }
    FD_BOX_POOL_TOTAL.fetch_sub(1, Ordering::AcqRel);
    drop(boxed);
}

enum PreparedFileDescriptorInner<T: FileOps + 'static> {
    Inline,
    Boxed {
        ptr: core::ptr::NonNull<u8>,
        class: HeapClass,
        charge: Option<HeapCharge>,
        _marker: core::marker::PhantomData<T>,
    },
}

/// caller performs externally visible work. Finalization only initializes the
/// already-allocated slot and writes into the inline SBO buffer or pre-admitted
/// boxed slot; it cannot allocate or fail.
#[must_use = "dropping a prepared descriptor releases its private allocation and admission"]
pub struct PreparedFileDescriptor<T: FileOps + 'static> {
    inner: PreparedFileDescriptorInner<T>,
}

impl<T: FileOps + 'static> Drop for PreparedFileDescriptor<T> {
    fn drop(&mut self) {
        if let PreparedFileDescriptorInner::Boxed {
            ptr, class, charge, ..
        } = &mut self.inner
        {
            if let Some(charge) = charge.take() {
                try_push_recycled_fd_box(
                    *ptr,
                    core::mem::size_of::<T>(),
                    core::mem::align_of::<T>(),
                    *class,
                    charge,
                );
            }
        }
    }
}

impl<T: FileOps + 'static> PreparedFileDescriptor<T> {
    pub fn try_new(class: HeapClass) -> Result<Self, ()> {
        if fd_fits_inline::<T>() {
            return Ok(Self {
                inner: PreparedFileDescriptorInner::Inline,
            });
        }
        let size = core::mem::size_of::<T>();
        let align = core::mem::align_of::<T>();
        let owner_key = mm::heap_admission::current_owner_key();
        if let Some((ptr, charge)) = try_pop_recycled_fd_box(size, align, class, owner_key) {
            return Ok(Self {
                inner: PreparedFileDescriptorInner::Boxed {
                    ptr,
                    class,
                    charge: Some(charge),
                    _marker: core::marker::PhantomData,
                },
            });
        }
        let bytes = allocation_charge_bytes(size, align).map_err(|_| ())?;
        let reservation = try_reserve_heap(class, bytes).map_err(|_| ())?;
        let storage = Box::<T>::try_new_uninit().map_err(|_| ())?;
        let charge = reservation.commit().map_err(|_| ())?;
        let ptr = unsafe { core::ptr::NonNull::new_unchecked(Box::into_raw(storage).cast::<u8>()) };
        Ok(Self {
            inner: PreparedFileDescriptorInner::Boxed {
                ptr,
                class,
                charge: Some(charge),
                _marker: core::marker::PhantomData,
            },
        })
    }

    /// Initialize and publish the already-admitted descriptor allocation.
    ///
    /// This function is intentionally infallible. For boxed descriptors,
    /// `Drop` destroys the concrete value and deallocates (or recycles) the
    /// backing slot strictly before releasing admission.
    pub fn finalize(mut self, value: T) -> FileDescriptor {
        match &mut self.inner {
            PreparedFileDescriptorInner::Inline => {
                debug_assert!(fd_fits_inline::<T>());
                let mut storage = [core::mem::MaybeUninit::<u64>::uninit(); INLINE_FD_WORDS];
                unsafe {
                    storage.as_mut_ptr().cast::<T>().write(value);
                }
                FileDescriptor {
                    storage: FileDescriptorStorage::Inline {
                        buf: core::cell::UnsafeCell::new(storage),
                        vtable: InlineFileOpsVtable::for_type::<T>(),
                    },
                }
            }
            PreparedFileDescriptorInner::Boxed {
                ptr, class, charge, ..
            } => {
                let ptr = *ptr;
                let class = *class;
                let charge = charge
                    .take()
                    .expect("prepared file descriptor lost its heap charge");
                unsafe {
                    ptr.as_ptr().cast::<T>().write(value);
                }
                FileDescriptor {
                    storage: FileDescriptorStorage::Boxed {
                        ptr,
                        vtable: InlineFileOpsVtable::for_type::<T>(),
                        class,
                        charge: Some(charge),
                    },
                }
            }
        }
    }
}

enum FileDescriptorStorage {
    Inline {
        /// Wrapped in `UnsafeCell` so `FileOps` implementations that use
        /// interior mutability through `&self` (e.g. `PipeHandle::cap_id` via
        /// `spin::once::Once`, or atomic status flags) remain sound under
        /// Rust's aliasing rules when reached through `Deref` / `AsRef`.
        buf: core::cell::UnsafeCell<[core::mem::MaybeUninit<u64>; INLINE_FD_WORDS]>,
        vtable: &'static InlineFileOpsVtable,
    },
    Boxed {
        ptr: core::ptr::NonNull<u8>,
        vtable: &'static InlineFileOpsVtable,
        class: HeapClass,
        charge: Option<HeapCharge>,
    },
}

/// Exact-lifetime owner for a file-operations descriptor.
///
/// Small `FileOps` handles (`<= 40` bytes, `align <= 8`, including
/// `ConsoleFile`, `PipeHandle`, `SocketFile`, and namespace FDs) are stored
/// inline without heap allocation or per-descriptor slab/admission overhead.
/// Larger handles (`FileHandle`) use the boxed variant backed by a bounded
/// per-CPU owner-isolated recycle pool while preserving RF180-37 drop order
/// (payload drop + deallocate strictly before uncharge).
pub struct FileDescriptor {
    storage: FileDescriptorStorage,
}

// SAFETY: Every concrete `T` placed into `FileDescriptorStorage::Inline` or
// `Boxed` implements `FileOps: Send + Sync + 'static`, and `HeapCharge` is
// `Send + Sync`.
unsafe impl Send for FileDescriptor {}
unsafe impl Sync for FileDescriptor {}

impl Drop for FileDescriptor {
    #[inline]
    fn drop(&mut self) {
        match &mut self.storage {
            FileDescriptorStorage::Inline { buf, vtable } => unsafe {
                (vtable.drop_in_place)(buf.get_mut().as_mut_ptr().cast::<u8>());
            },
            FileDescriptorStorage::Boxed {
                ptr,
                vtable,
                class,
                charge,
            } => {
                unsafe {
                    (vtable.drop_in_place)(ptr.as_ptr());
                }
                if let Some(charge) = charge.take() {
                    try_push_recycled_fd_box(*ptr, vtable.size, vtable.align, *class, charge);
                }
            }
        }
    }
}

impl FileDescriptor {
    /// Admit and allocate a descriptor before constructing/publishing it.
    #[inline]
    pub fn try_prepare<T: FileOps + 'static>(
        class: HeapClass,
    ) -> Result<PreparedFileDescriptor<T>, ()> {
        PreparedFileDescriptor::try_new(class)
    }

    /// Convenience for side-effect-free values. Transactions with external
    /// ownership changes should call `try_prepare` first and `finalize` last.
    #[inline]
    pub fn try_new<T: FileOps + 'static>(value: T, class: HeapClass) -> Result<Self, ()> {
        Self::try_prepare(class).map(|prepared| prepared.finalize(value))
    }

    #[inline]
    pub fn try_clone(&self) -> Result<Self, ()> {
        (**self).try_clone_box()
    }
}

impl core::ops::Deref for FileDescriptor {
    type Target = dyn FileOps;

    #[inline]
    fn deref(&self) -> &Self::Target {
        match &self.storage {
            FileDescriptorStorage::Inline { buf, vtable } => unsafe {
                &*(vtable.as_ref)(buf.get().cast::<u8>())
            },
            FileDescriptorStorage::Boxed { ptr, vtable, .. } => unsafe {
                &*(vtable.as_ref)(ptr.as_ptr())
            },
        }
    }
}

impl core::ops::DerefMut for FileDescriptor {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        match &mut self.storage {
            FileDescriptorStorage::Inline { buf, vtable } => unsafe {
                &mut *(vtable.as_mut)(buf.get_mut().as_mut_ptr().cast::<u8>())
            },
            FileDescriptorStorage::Boxed { ptr, vtable, .. } => unsafe {
                &mut *(vtable.as_mut)(ptr.as_ptr())
            },
        }
    }
}

impl AsRef<dyn FileOps> for FileDescriptor {
    #[inline]
    fn as_ref(&self) -> &(dyn FileOps + 'static) {
        match &self.storage {
            FileDescriptorStorage::Inline { buf, vtable } => unsafe {
                &*(vtable.as_ref)(buf.get().cast::<u8>())
            },
            FileDescriptorStorage::Boxed { ptr, vtable, .. } => unsafe {
                &*(vtable.as_ref)(ptr.as_ptr())
            },
        }
    }
}

impl core::fmt::Debug for FileDescriptor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        (**self).fmt(f)
    }
}

/// 内核栈分配错误
#[derive(Debug, Clone, Copy)]
pub enum KernelStackError {
    /// 栈地址已被映射（PID 复用时可能发生）
    AlreadyMapped,
    /// 物理内存分配失败
    AllocationFailed,
    /// 页表映射失败
    MapFailed,
    /// R103-I2 FIX: 地址计算溢出（PID 超出内核栈地址空间范围）
    AddressOverflow,
    /// R180-12: fixed RCU callback pool is full. No stack was allocated.
    CallbackPoolExhausted,
    /// The recycled PID's previous stack is still awaiting RCU reclamation or
    /// its batched TLB flush (`kstack_flush`).
    ReclaimPending,
}

/// 进程创建错误
///
/// SECURITY FIX Z-7: 进程创建失败时必须正确报告错误，而非静默回退
#[derive(Debug, Clone, Copy)]
pub enum ProcessCreateError {
    /// 内核栈分配失败
    KernelStackAllocFailed(KernelStackError),
    /// R29-5 FIX: PID 空间耗尽（内核栈地址空间溢出）
    PidExhausted,
    /// Whole-heap admission or a fallible PCB allocation failed.
    OutOfMemory,
    /// F.1: PID namespace chain assignment failed
    NamespaceError,
}

/// R29-5 FIX: Maximum PID before kernel stack address overflow
///
/// Each process gets a kernel stack at KSTACK_BASE + slide + pid * KSTACK_STRIDE.
/// LEAD-KSTACK-WINDOW-1: the largest PID whose slot still ends inside the
/// kernel-stack region at the maximum KASLR slide:
/// (KSTACK_REGION_END - KSTACK_BASE - KSTACK_MAX_SLIDE) / KSTACK_STRIDE - 1
/// = 50,971 (was (u64::MAX - KSTACK_BASE) / KSTACK_STRIDE, which bounded only
/// the arithmetic and let slots run into the fixed windows).
pub const MAX_PID: ProcessId = ((mm::KSTACK_REGION_END - KSTACK_BASE - security::KSTACK_MAX_SLIDE)
    / KSTACK_STRIDE
    - 1) as ProcessId;

/// R106-11 (P0-4): User-visible PID upper bound (Linux default: 32768).
///
/// Bounded separately from `MAX_PID` (kernel stack address space limit) so PID
/// recycling keeps the process table bounded and prevents PID exhaustion under
/// fork/exit churn. Valid PIDs are in [1, PID_MAX].
pub const PID_MAX: ProcessId = 32_768;

// LEAD-KSTACK-WINDOW-1: every PID's slot, at every slide, stays inside the
// kernel-stack region, which ends below every fixed high-half window.
const _: () = assert!(PID_MAX <= MAX_PID);
const _: () = assert!(
    KSTACK_BASE + security::KSTACK_MAX_SLIDE + (PID_MAX as u64 + 1) * KSTACK_STRIDE
        <= mm::KSTACK_REGION_END
);

/// R180-12: every valid PID has one dedicated RCU stack-lifecycle slot.
/// This is an admission invariant, not a reduction of the PID/task capability.
pub const KERNEL_STACK_ADMISSION_LIMIT: usize = crate::rcu::RCU_STACK_CALLBACK_CAPACITY;
const _: () = assert!(KERNEL_STACK_ADMISSION_LIMIT == PID_MAX);

/// RF180-3 FIX: PIDs detached for Phase-2 reap cleanup remain unavailable
/// until every raw-PID subsystem callback has completed.  A thread-group ID
/// remains pinned as well until every member has left `PROCESS_TABLE` and all
/// concurrent Phase-2 cleanups for that group have finished.
///
/// The table slot must be removed before callbacks because they re-enter
/// PROCESS_TABLE, but making the numeric PID immediately reusable lets futex
/// owner/waiter metadata either mutate a successor or survive into it.  This
/// fixed bitmap is allocation-free and is consulted by the PID allocator.
const REAPING_PID_WORDS: usize = (PID_MAX + 64) / 64;

struct ReapingPidState {
    bits: [u64; REAPING_PID_WORDS],
    /// Number of detached members whose Phase-2 cleanup still references this
    /// raw TGID.  `u16` covers the complete bounded PID space.
    tgid_inflight: [u16; PID_MAX + 1],
}

static REAPING_PID_STATE: Mutex<ReapingPidState> = Mutex::new(ReapingPidState {
    bits: [0; REAPING_PID_WORDS],
    tgid_inflight: [0; PID_MAX + 1],
});

#[inline]
fn reaping_pid_is_set(state: &ReapingPidState, pid: ProcessId) -> bool {
    let word = pid / 64;
    let bit = pid % 64;
    state
        .bits
        .get(word)
        .map(|value| (*value & (1u64 << bit)) != 0)
        .unwrap_or(true)
}

#[inline]
fn set_reaping_bit(state: &mut ReapingPidState, pid: ProcessId) {
    if let Some(value) = state.bits.get_mut(pid / 64) {
        *value |= 1u64 << (pid % 64);
    }
}

#[inline]
fn clear_reaping_bit(state: &mut ReapingPidState, pid: ProcessId) {
    if let Some(value) = state.bits.get_mut(pid / 64) {
        *value &= !(1u64 << (pid % 64));
    }
}

/// Begin one detached task's raw-PID/TGID cleanup transaction.
///
/// Caller holds `PROCESS_TABLE`, so allocator observation is atomic with the
/// slot detach.  Pinning `tgid` prevents a new process from becoming a leader
/// with the same numeric TGID while surviving old-group members still own
/// futex buckets keyed by `(tgid, uaddr)`.
fn begin_reaping_identity(pid: ProcessId, tgid: ProcessId) {
    let mut state = REAPING_PID_STATE.lock();
    set_reaping_bit(&mut state, pid);
    set_reaping_bit(&mut state, tgid);
    if let Some(inflight) = state.tgid_inflight.get_mut(tgid) {
        *inflight = inflight
            .checked_add(1)
            .expect("reaping TGID inflight count exceeds PID_MAX");
    }
}

/// Complete one detached task's cleanup and release recyclable identities only
/// after the old thread group has no table members and no other Phase-2 reaper.
fn finish_reaping_identity(pid: ProcessId, tgid: ProcessId, group: &ThreadGroup) {
    // Lock order matches the allocator and all table scanners:
    // PROCESS_TABLE -> REAPING_PID_STATE. Holding PROCESS_TABLE keeps slot
    // visibility and reaping-bit release atomic with `allocate_global_pid`,
    // while `group.members()` tracks exact PROCESS_TABLE membership for `tgid`
    // in O(1) without scanning all PID slots or locking unrelated PCBs.
    let _table = PROCESS_TABLE.lock();
    let group_has_table_member = group.members() > 0;

    let mut state = REAPING_PID_STATE.lock();
    let remaining = match state.tgid_inflight.get_mut(tgid) {
        Some(inflight) if *inflight > 0 => {
            *inflight -= 1;
            *inflight
        }
        _ => {
            // Bookkeeping corruption must fail closed: retain both bits.
            klog!(
                Error,
                "RF180-3: missing reaping TGID reference for pid={} tgid={}",
                pid,
                tgid
            );
            return;
        }
    };

    // A non-leader PID is no longer present in any raw-PID callback after this
    // point.  The group leader/TGID has the stronger group-wide lifetime below.
    if pid != tgid {
        clear_reaping_bit(&mut state, pid);
    }
    if !group_has_table_member && remaining == 0 {
        clear_reaping_bit(&mut state, tgid);
    }
}

/// GAP-5 leader exec: whether a reaped member of `tgid` is still in its Phase-2
/// cleanup (`free_process_resources` and the raw-PID callbacks).
pub(crate) fn tgid_reap_in_flight(tgid: ProcessId) -> bool {
    REAPING_PID_STATE
        .lock()
        .tgid_inflight
        .get(tgid)
        .is_some_and(|inflight| *inflight > 0)
}

/// 计算指定 PID 的内核栈虚拟地址范围
///
/// 返回 Ok((栈底, 栈顶))，栈向下生长，栈顶用于 TSS.rsp0
///
/// # R103-I2 FIX
///
/// Returns `Err(KernelStackError::AddressOverflow)` instead of panicking
/// when the PID causes address arithmetic to overflow.  Although current
/// callers validate `pid <= MAX_PID`, this function is `pub` and future
/// call sites might not enforce the bound.  Returning `Result` makes the
/// contract explicit and prevents kernel panics from propagating.
#[inline]
pub fn kernel_stack_slot(pid: ProcessId) -> Result<(VirtAddr, VirtAddr), KernelStackError> {
    // H.2 Partial KASLR: Apply boot-time random slide to the kernel stack region
    // base. This prevents attackers from predicting per-process kernel stack addresses
    // even when the kernel text is at a fixed address.
    kernel_stack_slot_at(pid, security::kernel_stack_slide())
}

/// `kernel_stack_slot` for an explicit slide (the layout test drives every
/// PID at the extreme slides).
#[inline]
fn kernel_stack_slot_at(
    pid: ProcessId,
    slide: u64,
) -> Result<(VirtAddr, VirtAddr), KernelStackError> {
    // R102-8 FIX: Use checked arithmetic to prevent silent wrapping on invalid PID.
    // R103-I2 FIX: Propagate overflow as error instead of panicking.
    let kstack_base = KSTACK_BASE
        .checked_add(slide)
        .ok_or(KernelStackError::AddressOverflow)?;
    let slot_offset = (pid as u64)
        .checked_mul(KSTACK_STRIDE)
        .ok_or(KernelStackError::AddressOverflow)?;
    let guard_base_addr = kstack_base
        .checked_add(slot_offset)
        .ok_or(KernelStackError::AddressOverflow)?;

    let guard_bytes = KSTACK_GUARD_PAGES as u64 * PAGE_SIZE; // compile-time constant, safe
    let stack_base_addr = guard_base_addr
        .checked_add(guard_bytes)
        .ok_or(KernelStackError::AddressOverflow)?;

    let stack_bytes = KSTACK_PAGES as u64 * PAGE_SIZE; // compile-time constant, safe
    let stack_top_addr = stack_base_addr
        .checked_add(stack_bytes)
        .ok_or(KernelStackError::AddressOverflow)?;
    // LEAD-KSTACK-WINDOW-1: never hand out a slot past the region (a PID
    // above MAX_PID, or a slide past KSTACK_MAX_SLIDE).
    if stack_top_addr > mm::KSTACK_REGION_END {
        return Err(KernelStackError::AddressOverflow);
    }

    Ok((
        VirtAddr::new(stack_base_addr),
        VirtAddr::new(stack_top_addr),
    ))
}

/// 为指定 PID 分配并映射带守护页的内核栈
///
/// 在共享的内核页表上映射，所有进程地址空间均可见。
/// 守护页不映射物理帧，访问时会触发页错误。
///
/// # Returns
///
/// 成功返回 (栈底, 栈顶)，失败返回错误
pub fn allocate_kernel_stack(
    pid: ProcessId,
) -> Result<
    (
        VirtAddr,
        VirtAddr,
        PhysFrame<Size4KiB>,
        crate::rcu::RcuCallbackPermit,
    ),
    KernelStackError,
> {
    let (stack_base, stack_top) = kernel_stack_slot(pid)?;
    // R180-12: reserve deferred-reclamation capacity before allocating frames
    // or publishing mappings. Pool exhaustion is ordinary creation backpressure.
    let reclaim_permit =
        crate::rcu::try_reserve_stack_callback(pid).map_err(|error| match error {
            crate::rcu::RcuBackpressure::StackCallbackLimit => KernelStackError::ReclaimPending,
            crate::rcu::RcuBackpressure::CallbackPoolExhausted => {
                KernelStackError::CallbackPoolExhausted
            }
        })?;
    // R103-I2 FIX: Derive guard_base from stack_base using checked arithmetic
    // instead of the previous unchecked `KSTACK_BASE + pid as u64 * KSTACK_STRIDE`.
    let guard_bytes = KSTACK_GUARD_PAGES as u64 * PAGE_SIZE;
    let guard_base_addr = stack_base
        .as_u64()
        .checked_sub(guard_bytes)
        .ok_or(KernelStackError::AddressOverflow)?;
    let guard_base = VirtAddr::new(guard_base_addr);

    let mut frame_alloc = FrameAllocator::new();
    let mut rollback_data_frame: Option<PhysFrame<Size4KiB>> = None;
    let mut rollback_table_frames: [Option<PhysFrame<Size4KiB>>; KSTACK_PT_LEDGER_CAPACITY] =
        [None; KSTACK_PT_LEDGER_CAPACITY];
    let mut rollback_table_count = 0usize;
    let mut rollback_quarantine = false;

    let stack_size = (KSTACK_PAGES as u64 * PAGE_SIZE) as usize;
    let mapped_result = unsafe {
        page_table::with_kernel_manager(VirtAddr::new(0), |mgr| {
            // 检查整个 slot（守护页 + 栈页）是否已被映射（单次按 PT 批量检查）
            let total_pages = KSTACK_PAGES + KSTACK_GUARD_PAGES;
            if !mgr.page_range_slots_unused(Page::containing_address(guard_base), total_pages) {
                return Err(KernelStackError::AlreadyMapped);
            }

            // 优先从 post-shootdown 预清零的 order-3 栈帧缓存弹出（免去 Buddy 锁与热路径 32 KiB 清零），
            // 未命中再向 Buddy 分配连续物理帧。
            let (phys_start_frame, already_zeroed) =
                if let Some(cached) = crate::kstack_flush::try_pop_zeroed_kstack_frame() {
                    (cached, true)
                } else {
                    let fresh = frame_alloc
                        .allocate_contiguous_frames(KSTACK_PAGES)
                        .ok_or(KernelStackError::AllocationFailed)?;
                    (fresh, false)
                };
            let phys_start = phys_start_frame.start_address();

            // R128-1 FIX: 内核栈页标志：可写、不可执行。
            // 不使用 GLOBAL 标志：per-process 内核栈在 PID 回收时会被解映射并重新分配。
            // GLOBAL TLB 条目跨 CR3 切换持久化，且现有 TLB shootdown 路径
            // (invpcid_all_nonglobal / flush_all_local) 不刷新 GLOBAL 条目。
            // 移除 GLOBAL 可确保 CR3 切换自动清除 stale 条目，
            // 消除 PID 回收后 stale GLOBAL TLB 导致的内核栈 UAF 风险。
            let flags =
                PageTableFlags::PRESENT | PageTableFlags::WRITABLE | PageTableFlags::NO_EXECUTE;

            // 映射栈页（守护页不映射，自动触发页错误）。
            // Map with a fixed rollback ledger and single-PT batched writes
            // (no per-page invlpg on fresh unused -> present PTEs).
            let mut pt_recorder = KernelStackPtRecorder::new(&mut frame_alloc);
            if let Err((mapped_pages, _)) = mgr.map_contiguous_kernel_pages_no_flush(
                Page::containing_address(stack_base),
                phys_start_frame,
                KSTACK_PAGES,
                flags,
                &mut pt_recorder,
            ) {
                // Freeze the table-frame provenance record before any
                // rollback mutation. No allocation occurs below this point.
                let (tracked_tables, tracked_len) = pt_recorder.into_record();

                // First prove every installed leaf still maps the exact
                // order-3 (KSTACK_PAGES) block allocated by this transaction. If proof
                // fails, mutate nothing and quarantine both the mapping and
                // PID-indexed RCU permit.
                let mut leaves_valid = true;
                for rollback in 0..mapped_pages {
                    let rollback_page =
                        Page::containing_address(stack_base + (rollback as u64 * PAGE_SIZE));
                    let expected =
                        PhysFrame::containing_address(phys_start + (rollback as u64 * PAGE_SIZE));
                    if mgr.translate_page_4k(rollback_page) != Some(expected) {
                        leaves_valid = false;
                        break;
                    }
                }

                let mut cleared = 0usize;
                let mut matched = 0usize;
                if leaves_valid {
                    for rollback in (0..mapped_pages).rev() {
                        let rollback_page =
                            Page::containing_address(stack_base + (rollback as u64 * PAGE_SIZE));
                        let expected = PhysFrame::containing_address(
                            phys_start + (rollback as u64 * PAGE_SIZE),
                        );
                        match mgr.unmap_page(rollback_page) {
                            Ok(actual) => {
                                cleared += 1;
                                if actual == expected {
                                    matched += 1;
                                } else {
                                    leaves_valid = false;
                                    break;
                                }
                            }
                            Err(_) => {
                                leaves_valid = false;
                                break;
                            }
                        }
                    }
                }

                // These high-half tables are shared by many distinct CR3
                // roots. A current-CR3 range shootdown is insufficient.
                if cleared != 0 {
                    mm::flush_all_address_spaces();
                }

                if leaves_valid && matched == mapped_pages {
                    let report = mgr.rollback_tracked_leaf_tables(
                        stack_base,
                        stack_size,
                        &tracked_tables,
                        tracked_len,
                        &mut rollback_table_frames,
                        false,
                    );
                    if report.all_accounted {
                        rollback_table_count = report.reclaimed_count;
                        rollback_data_frame = Some(phys_start_frame);
                    } else {
                        // R180-12 FIX: an incomplete hierarchy report can
                        // mean that a recorder-owned table still contains an
                        // unexpected leaf.  Even though the requested stack
                        // leaves were removed, that leaf may alias the same
                        // buddy block.  Quarantine the detached table frames
                        // and data block together; freeing either would turn
                        // an accounting anomaly into mapped-frame reuse.
                        rollback_table_count = 0;
                        rollback_quarantine = true;
                    }
                } else {
                    rollback_quarantine = true;
                }
                return Err(KernelStackError::MapFailed);
            }

            // ST-K2-P2(c): the tables built here outlive this stack.
            #[cfg(feature = "syscall_test")]
            crate::fork::shared_fault_test::note_kernel_stack_tables(pt_recorder.len);

            Ok((stack_base, stack_top, phys_start_frame, already_zeroed))
        })
    };

    match mapped_result {
        Ok((stack_base, stack_top, phys_start_frame, already_zeroed)) => {
            if !already_zeroed {
                // Zero the newly mapped 32 KiB kernel stack OUTSIDE `KERNEL_PT_LOCK`
                // (with interrupts enabled). This PID is still unpublished under
                // `NEXT_PID_HINT` and all KSTACK_PAGES leaves are already installed,
                // so no concurrent reader/unmapper can observe this slot while zeroing.
                unsafe {
                    core::ptr::write_bytes(stack_base.as_mut_ptr::<u8>(), 0, stack_size);
                }
            } else {
                #[cfg(debug_assertions)]
                {
                    let words = unsafe {
                        core::slice::from_raw_parts(
                            stack_base.as_ptr::<u64>(),
                            stack_size / core::mem::size_of::<u64>(),
                        )
                    };
                    debug_assert!(
                        words.iter().all(|&w| w == 0),
                        "pre-zeroed kstack cache returned non-zero bytes"
                    );
                }
            }
            Ok((stack_base, stack_top, phys_start_frame, reclaim_permit))
        }
        Err(error) => {
            let mut release_failed = false;
            for frame in rollback_table_frames
                .iter()
                .take(rollback_table_count)
                .flatten()
                .copied()
            {
                if frame_alloc.try_deallocate_frame(frame).is_err() {
                    release_failed = true;
                }
            }
            if let Some(frame) = rollback_data_frame {
                if frame_alloc
                    .try_deallocate_contiguous_frames(frame, KSTACK_PAGES)
                    .is_err()
                {
                    release_failed = true;
                }
            }

            if rollback_quarantine || release_failed {
                // Dropping the permit would make the PID/VA slot reusable after
                // a rollback whose physical/table ownership was not completely
                // proven. Permanently pin it fail-closed.
                core::mem::forget(reclaim_permit);
            }
            Err(error)
        }
    }
}

/// 进程状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessState {
    /// R180-19: fully constructed enough to own a reserved scheduler slot, but
    /// not yet committed/runnable.  Wake paths do not treat this as Blocked,
    /// and scheduler selection admits only `Ready`, so no signal can publish a
    /// pre-COW child early.
    Provisioning,
    /// 就绪状态，等待被调度
    Ready,
    /// 运行状态
    Running,
    /// 阻塞状态（等待I/O或其他事件）
    Blocked,
    /// 暂停状态（如 SIGSTOP）
    Stopped,
    /// 睡眠状态
    Sleeping,
    /// 僵尸状态（已终止但未被父进程回收）
    Zombie,
    /// 已终止
    Terminated,
}

/// N3.5: FPU/SIMD/XSAVE 区域大小（832 字节，64B 对齐）
const FXSAVE_SIZE: usize = 832;
const _: () = assert!(FXSAVE_SIZE == crate::fpu::FPU_STATE_SIZE);

/// 512 字节的 FXSAVE/FXRSTOR 区域
/// 按 64 字节对齐以兼容 XSAVE 路径
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct FxSaveArea {
    pub data: [u8; FXSAVE_SIZE],
}

impl core::fmt::Debug for FxSaveArea {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FxSaveArea").finish_non_exhaustive()
    }
}

impl Default for FxSaveArea {
    fn default() -> Self {
        let mut area = FxSaveArea {
            data: [0; FXSAVE_SIZE],
        };
        // 设置默认的 FCW（FPU Control Word）：双精度、所有异常屏蔽
        area.data[0] = 0x7F;
        area.data[1] = 0x03;
        // 设置默认的 MXCSR（SSE Control/Status）：所有异常屏蔽
        area.data[24] = 0x80;
        area.data[25] = 0x1F;
        area
    }
}

/// CPU上下文（用于进程切换）
///
/// 包含通用寄存器和 FPU/SIMD 状态，与 arch::Context 布局一致
#[derive(Debug, Clone, Copy)]
#[repr(C, align(64))]
pub struct Context {
    // 通用寄存器 (偏移 0x00 - 0x7F)
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub rsp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,

    // 指令指针和标志 (偏移 0x80 - 0x8F)
    pub rip: u64,
    pub rflags: u64,

    // 段寄存器 (偏移 0x90 - 0x9F)
    pub cs: u64,
    pub ss: u64,

    // 填充以对齐 FxSaveArea 到 64 字节边界 (偏移 0xA0 - 0xBF)
    _padding: [u64; 4],

    /// FPU/SIMD 保存区 (偏移 0xC0)
    pub fx: FxSaveArea,
}

impl Context {
    /// N3.5: Zero-initialized `const` constructor so static `.bss` per-CPU shadow
    /// slots require zero heap allocation and zero ELF `.data` bytes.
    pub const fn new_zeroed() -> Self {
        Self {
            rax: 0,
            rbx: 0,
            rcx: 0,
            rdx: 0,
            rsi: 0,
            rdi: 0,
            rbp: 0,
            rsp: 0,
            r8: 0,
            r9: 0,
            r10: 0,
            r11: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            rip: 0,
            rflags: 0,
            cs: 0,
            ss: 0,
            _padding: [0; 4],
            fx: FxSaveArea {
                data: [0; FXSAVE_SIZE],
            },
        }
    }

    /// Issue #109 §3.1: Initialize a default `Context` (704 bytes including
    /// the 512-byte `FxSaveArea`) directly in uninitialized storage without
    /// staging a `Context` temporary on the caller's stack.
    ///
    /// # Safety
    /// `dst` must point to valid, aligned, writable storage for `Context`.
    pub unsafe fn init_in_place(dst: *mut Self) {
        // Zero all general-purpose registers, padding, and the 512-byte FXSAVE area.
        core::ptr::write_bytes(dst, 0, 1);
        core::ptr::addr_of_mut!((*dst).rflags).write(0x202); // IF (中断使能) 位设置
        core::ptr::addr_of_mut!((*dst).cs).write(0x08); // 内核代码段
        core::ptr::addr_of_mut!((*dst).ss).write(0x10); // 内核数据段
        let fx_data = core::ptr::addr_of_mut!((*dst).fx.data) as *mut u8;
        // 默认 FCW（双精度、屏蔽所有异常）与 MXCSR（屏蔽所有 SSE 异常）
        fx_data.add(0).write(0x7F);
        fx_data.add(1).write(0x03);
        fx_data.add(24).write(0x80);
        fx_data.add(25).write(0x1F);
    }
}

impl Default for Context {
    fn default() -> Self {
        let mut ctx = core::mem::MaybeUninit::<Self>::uninit();
        // SAFETY: `ctx` is valid aligned storage and `init_in_place` initializes all fields.
        unsafe {
            Self::init_in_place(ctx.as_mut_ptr());
            ctx.assume_init()
        }
    }
}

/// D3-ARC-MM-SHARED: Shared virtual memory metadata for an address space.
///
/// Under CLONE_VM (threads), all tasks sharing a physical address space (CR3)
/// also share a single `MmState` via `Arc<Mutex<MmState>>`. This eliminates
/// the prior per-task `mmap_regions`/`brk` snapshot model that required 7+
/// sync_vm_siblings_* functions and caused systemic cgroup accounting bugs
/// (D2-RES-CGROUP-CLONE: R123-R127, R139-R142, R146-R147, R161).
///
/// For non-CLONE_VM processes (regular fork), each child gets an independent
/// `MmState` built field-by-field in `fork_inner`, with `mmap_regions` cloned
/// fallibly via `FallibleOrderedMap::from_sorted_vec` (no infallible deep copy).
///
/// Lock ordering: Process → MmState (never reverse).
///
/// `MmState` deliberately does NOT derive `Clone`: `mmap_regions` is a
/// `FallibleOrderedMap` (next-phase #11 / R165-14) whose only growth path is the
/// allocation-fallible `try_clone`, so an infallible `derive(Clone)` would
/// reintroduce the OOM-abort class. Use `try_*` paths instead.
#[derive(Debug)]
pub struct MmState {
    /// D2-MMAP-LIFECYCLE: mmap region tracking (base_addr -> length_with_flags).
    ///
    /// ## Encoding Contract
    ///
    /// Each value packs a page-aligned length in bits [63:12] with flags in bits [11:0]:
    ///
    /// | Bits | Name | Lifecycle | Description |
    /// |------|------|-----------|-------------|
    /// | 0 | PENDING_MAP | Transient | Phase 1 reservation; cleared on Phase 3 commit or rollback |
    /// | 1 | PENDING_UNMAP | Transient | Region marked for removal; cleared after unmap+dealloc |
    /// | 2 | PROT_NONE | Persistent | Pure address reservation, no physical frames allocated |
    /// | 3 | PROT_READ | Persistent | POSIX PROT_READ permission |
    /// | 4 | PROT_WRITE | Persistent | POSIX PROT_WRITE permission |
    /// | 5 | PROT_EXEC | Persistent | POSIX PROT_EXEC permission |
    /// | 6 | PENDING_MPROTECT | Transient | mprotect Path A in progress; cleared on commit/rollback |
    ///
    /// ## Invariants
    ///
    /// 1. Length is always a multiple of PAGE_SIZE (4096)
    /// 2. At most ONE transient flag (PENDING_MAP | PENDING_UNMAP | PENDING_MPROTECT) per entry
    /// 3. Consumers MUST use `mmap_region_len()` to extract length, never raw value
    /// 4. Fork MUST strip transient flags via `& !MMAP_REGION_FLAG_TRANSIENT_MASK`
    /// 5. `compute_cgroup_charged_bytes()` MUST skip PROT_NONE entries
    /// 6. Concurrent mprotect MUST check PENDING_MPROTECT before setting (R164-2)
    ///
    /// D2-MMAP-LIFECYCLE Phase 2: values are the typed `MmapEntry` newtype
    /// (a `#[repr(transparent)]` wrapper over the same packed word) so the magic
    /// bit-arithmetic above is accessed through named, contract-enforcing methods.
    ///
    /// R186-4 FIX: Migrated from bare FallibleOrderedMap to AdmittedMap<HeapClass::CoreProcess>.
    /// The map now charges its backing Vec capacity (not len) to the per-process heap budget at
    /// construction and growth, and uncharges on Drop. This closes the VMA metadata admission gap.
    pub mmap_regions: mm::AdmittedMap<usize, crate::syscall::MmapEntry>,

    /// ST-K2-P2: demand-paged shared-anonymous regions keyed by their VMA
    /// base.  The Arc is cloned into regular fork children and shared directly
    /// by CLONE_VM siblings through the enclosing MmState Arc.
    pub shared_regions: mm::AdmittedMap<usize, Arc<crate::fork::SharedAnonRegion>>,

    /// N3.2b: file-backed mapping metadata keyed by VMA base address.
    /// Cloned on `fork()` and split in lockstep with `mmap_regions`.
    pub file_regions: mm::AdmittedMap<usize, FileMmapRegion>,

    /// N3.3: Immutable page-aligned `[start, end)` spans of loaded ELF `PT_LOAD`
    /// segments (main executable + optional `PT_INTERP` dynamic linker), shared
    /// via `Arc` across `fork()` so RELRO `mprotect` visibility requires zero
    /// per-fork heap allocations.
    pub elf_segments: Option<Arc<Vec<(usize, usize)>>>,

    /// Heap start address (page-aligned end of ELF BSS)
    pub brk_start: usize,

    /// Current program break
    pub brk: usize,

    /// Next auto-allocated mmap start address
    pub next_mmap_addr: usize,

    /// Cgroup memory bytes charged via sys_mmap / sys_brk.
    /// Under shared MmState, this is per-address-space (not per-task).
    /// Non-last CLONE_VM exit must NOT uncharge; last exit uncharges all.
    pub vm_charged_bytes: u64,

    /// Resident physical bytes actually faulted into lazy private-anonymous VMAs
    /// (`MMAP_REGION_FLAG_LAZY_ANON`). Tracked separately from `vm_charged_bytes`
    /// so OOM victim selection counts only materialized resident frames rather
    /// than untouched virtual reservations.
    pub lazy_anon_resident_bytes: u64,

    /// N3.2a: Total bytes of VMAs currently pinned with `mlock()`/`mlockall()`.
    /// Cleared in children on `fork()` (POSIX non-inheritance) and reset on `exec()`.
    pub locked_vm_bytes: u64,

    /// N3.2a: Active `mlockall()` flags (`MCL_CURRENT` / `MCL_FUTURE` / `MCL_ONFAULT`).
    /// Cleared on `munlockall()`, `fork()`, and `exec()`.
    pub mlockall_flags: u32,

    /// N4.4: Per-address-space `membarrier(2)` registration bitmask
    /// (`PRIVATE_EXPEDITED`, `PRIVATE_EXPEDITED_SYNC_CORE`, `GLOBAL_EXPEDITED`).
    /// Shared across `CLONE_VM` threads, inherited on `fork()`, and reset to `0` on `exec()`.
    pub membarrier_state: u32,

    /// N4: Linux address-space dumpability (`SUID_DUMP_USER` = `true`,
    /// `SUID_DUMP_DISABLE` = `false`). Inherited on `fork()`, reset on `exec()`
    /// to `!at_secure`, and cleared when effective/fs credentials transition so
    /// a set-ID process that drops privileges remains nondumpable to unprivileged
    /// same-UID foreign `/proc/[pid]/exe` readers.
    pub dumpable: bool,

    /// N4: Owning user namespace of this address space (`mm->user_ns` in Linux).
    /// Checked independently of `target.user_ns` when authorizing foreign access
    /// to a nondumpable image (e.g. a `CLONE_VM | CLONE_NEWUSER` task whose
    /// image still belongs to an ancestor user namespace).
    pub user_ns: Arc<crate::user_namespace::UserNamespace>,

    /// Cgroup memory bytes charged by the ELF loader for PT_LOAD segments
    /// and the initial user stack. Uncharged on last-exit or subsequent exec.
    pub elf_charged_bytes: u64,

    /// J2-9 FIX: Cgroup MEMORY-controller bytes charged for the INTERMEDIATE
    /// page-table frames (PT/PD/PDPT) that `map_to` allocated to back this
    /// address space's anonymous `mmap()` mappings. Page-table memory is kernel
    /// memory (kmem) and rides `memory.max` (cgroup-v2 folds kmem into
    /// `memory.current`); without this term a tenant bypasses `memory.max` by
    /// forcing unbounded page-table growth. R171-CG1x0 FIX (M2-1 SLICE-0): this is
    /// NO LONGER monotonic — `sys_munmap` now reclaims the intermediate PT/PD frames
    /// it empties and uncharges this field per-frame via the `pt_charged_frames`
    /// ledger (frame identity, see below). Only the non-ledgered remainder
    /// (`pt_inherited_bytes`: fork-inherited + any Phase-3 OOM-fallback frames) is
    /// released wholesale at last exit (`free_process_resources`) and at exec image
    /// replacement (`sys_exec`, which frees the old AS synchronously). Follows the elf
    /// LIFECYCLE (copy-on-fork, parent charged at fork, child last-exit cancels)
    /// — NOT elf's value (the ELF loader charges ZERO page-table frames today).
    /// SCOPE: mmap + mprotect Path-A (PROT_NONE -> real materialization, M2-1
    /// SLICE-4a). brk-grow / COW-fault / ELF-image page-table frames are NOT yet
    /// counted (bounded, teardown-reclaimed, tracked deferred residual: SLICE-4b/4d).
    ///
    /// R171-CG1x0 FIX (M2-1 SLICE-0): scoped INVARIANT I' now governs this field:
    ///   `pt_charged_bytes == pt_inherited_bytes
    ///       + (pt_charged_frames.len() + shared_fault_pt_frames.len()) * 0x1000`
    /// The frame-identity ledger (`pt_charged_frames`) makes `sys_munmap` uncharge
    /// a reclaimed page-table frame IFF this AS charged it (on mmap or mprotect
    /// Path-A) — defeating the cross-origin `memory.max` bypass (a naive
    /// `min(0x1000, pt_charged_bytes)` decrement would debit a real charge for an
    /// UNCHARGED brk/ELF frame reclaimed by `prune_empty_tables_in_range`).
    pub pt_charged_bytes: u64,

    /// R171-CG1x0 FIX (M2-1 SLICE-0): per-address-space frame-identity provenance
    /// ledger for the page-table frames charged on `sys_mmap`, keyed by physical
    /// frame address (`frame.start_address().as_u64()`). `sys_munmap` reclaims a
    /// pruned PT/PD frame and uncharges `memory_current`/`pt_charged_bytes` for it
    /// IFF the frame is present here — provenance-correct, never a guessed
    /// constant. Populated under the Process+MmState hold at mmap Phase 3 (frames
    /// recorded by `RecordingFrameAllocator`), drained per-frame under the folded
    /// munmap Phase 3, and `clear()`ed wholesale at last-exit teardown and exec
    /// image replacement. `FallibleOrderedMap` ⇒ every insert is fallible
    /// (`try_reserve`); on OOM the frames fall back to `pt_inherited_bytes`
    /// (over-count-safe — they reclaim at teardown, never a bypass).
    ///
    /// R186-4 FIX: Migrated from bare FallibleOrderedMap to AdmittedMap<HeapClass::CoreProcess>.
    /// The map now charges its backing Vec capacity to the per-process heap budget at construction
    /// and growth, and uncharges on Drop. This closes the PT metadata admission gap.
    pub pt_charged_frames: mm::AdmittedMap<u64, ()>,
    /// First-touch PT identities. Capacity is reserved at shared mmap/fork,
    /// separately from eager allocations, so #PF can record without allocating.
    /// These frames belong to the AS, not the shared region (other VMAs may
    /// keep the same table alive). Both ledgers participate in invariant I'.
    pub shared_fault_pt_frames: mm::AdmittedMap<u64, ()>,

    /// R171-CG1x0 FIX (M2-1 SLICE-0): the portion of `pt_charged_bytes` that is
    /// NOT individually tracked in `pt_charged_frames` and therefore reclaims only
    /// at last-exit teardown / exec replacement, never per-munmap. Two sources:
    /// (1) fork inheritance — a child is born with `pt_inherited_bytes ==
    /// parent.pt_charged_bytes` and an EMPTY ledger (the child builds its own
    /// frames with different physical addresses, so parent frame keys are
    /// meaningless); (2) a Phase-3 ledger `try_reserve` OOM fallback. Keeping these
    /// in a separate basis preserves INVARIANT I' exactly across the fork seam (the
    /// naive single-field form would falsely fire I' the instant a forked child's
    /// first own mmap lands).
    pub pt_inherited_bytes: u64,

    /// R171-CG1x0 FIX (M2-1 SLICE-0): gates whether `sys_munmap` consults the
    /// `pt_charged_frames` ledger for THIS address space. `true` once the AS may hold
    /// its own ledgered mmap PT charges — it is a SKIP-the-known-empty-ledger gate,
    /// NOT a proof that every own PT charge is ledgered: a Phase-3 `try_reserve` OOM
    /// keeps the AS authoritative while parking those bytes in `pt_inherited_bytes`
    /// (safe — munmap simply won't find them in the ledger and they reclaim at
    /// teardown). A fresh AS is authoritative (empty ledger == no own charges). A
    /// forked child starts NON-authoritative (its whole `pt_charged_bytes` basis
    /// lives in `pt_inherited_bytes`, untracked by frame), flipping to authoritative
    /// on its first own `sys_mmap`. While non-authoritative the munmap PT leg skips
    /// the (empty) ledger scan; the inherited basis rides to teardown
    /// (over-count-safe). Reset to true at teardown / exec replacement.
    pub pt_ledger_authoritative: bool,

    /// Transient: bytes charged to cgroup via sys_brk growth not yet
    /// reflected in `brk`. Non-zero only while MmState lock is dropped
    /// for PT operations. Included by `compute_cgroup_charged_bytes()`.
    pub brk_pending_growth: u64,

    /// Transient: bytes charged by mprotect(PROT_NONE → real) not yet
    /// reflected in `mmap_regions`. Non-zero during PT operations.
    pub mprotect_pending_bytes: u64,

    /// LEAD-MREMAP-MIGRATE-1 FIX. Transient: bytes of in-flight `mremap`
    /// entries in `mmap_regions` that carry no cgroup charge. A relocation
    /// reserves `new_len` at the destination while the claimed source still
    /// counts `old_len`, but only the growth was charged; a PROT_NONE
    /// reservation was never charged. `compute_cgroup_charged_bytes` subtracts
    /// this, so a migration racing the lock-dropped page-table work moves
    /// exactly the charged bytes. Set in mremap Phase 1, cleared in the commit
    /// or rollback section that replaces the reservation.
    pub mremap_uncharged_reserve_bytes: u64,

    /// Subset of `mremap_uncharged_reserve_bytes` belonging to in-flight lazy
    /// private-anonymous `mremap` growth/relocation reservations (`PENDING_MAP |
    /// LAZY_ANON`). Excluded from `oom_resident_pages` subtraction because lazy
    /// reservations are already omitted from `rss_bytes`, keeping unrelated eager
    /// VMAs exact during concurrent lazy `mremap` Phase-2 snapshots.
    pub mremap_lazy_uncharged_reserve_bytes: u64,

    /// Transient: bytes charged by sys_exec (ELF loader) not yet reflected
    /// in `elf_charged_bytes`. Non-zero between load_elf() and exec commit.
    pub exec_pending_bytes: u64,

    /// R165-1/R165-2 FIX (D2-MM-BRK-RESV): Single-owner reservation that
    /// serializes concurrent `brk()` operations on a shared MmState
    /// (CLONE_VM / CLONE_THREAD siblings). `sys_brk` drops the MmState lock
    /// across irreversible page-table work; without a reservation a sibling
    /// `brk()` could move `mm.brk` in that window, leaving the just-freed
    /// shrink range as an unmapped hole inside the grown heap (self-SIGSEGV)
    /// or the just-mapped grow range leaked above the logical heap (cgroup
    /// under-count). While `true`, any other `brk()` returns the current break
    /// unchanged, so the lock-dropped PT work stays consistent with the commit.
    /// `fork()` is rejected while this is set (mirrors the mmap transient-state
    /// guard) so a child cannot inherit a half-applied heap.
    pub brk_in_progress: bool,

    /// R172-16: the in-flight `sys_brk` heap-grow VA range `[lo, hi)` (`old_top`,
    /// `new_top`), armed atomically with the mmap-overlap check while the grow drops the
    /// MmState lock for page-table work. `sys_mmap` rejects any placement intersecting it,
    /// so a CLONE_VM / CLONE_THREAD sibling mmap cannot land inside the grow window and be
    /// silently adopted into the heap (double VMA ownership + double cgroup uncharge).
    /// Inactive ⇔ `lo == hi` (both `0`). Carries NO charge — a pure VA placement-exclusion.
    pub brk_grow_resv_lo: usize,
    pub brk_grow_resv_hi: usize,

    /// M0-7 item7 SLICE 4 (user-stack demand-grow PRIMITIVE): the in-flight DATA
    /// charge for an in-progress `try_grow_user_stack`, the stack-lane twin of
    /// `brk_pending_growth`. The grow HARD-charges the DATA bytes to its snapshot
    /// cgroup, records them HERE, drops the Process lock for the irreversible
    /// page-table work, then on the migration-atomic commit MOVES them into
    /// `elf_charged_bytes`. `compute_cgroup_charged_bytes` sums this lane so a
    /// cgroup migration racing the lock-dropped window cannot under-transfer the
    /// in-flight charge (the R144-1 `brk_pending_growth` protection, on the stack
    /// lane). Reset to 0 on fork (child) and exec (clean slate); only ever nonzero
    /// between arming and the matching commit/rollback of a single grow.
    pub stack_grow_pending_bytes: u64,

    /// M0-7 item7 SLICE 4: the lowest COMMITTED (mapped) user main-stack VA — the
    /// demand-grow watermark. `0` = sentinel (no user image yet, e.g. `MmState::new`
    /// before exec); set to `elf_loader::user_stack_mapped_floor()` at the exec
    /// image-install commit and COPIED on fork (the grown region is COW-inherited,
    /// so the child shares the floor). `try_grow_user_stack` lowers it under the
    /// migration-atomic commit; SLICE 5 will drive it from the `#PF` arm. The DATA
    /// for `[new_floor, stack_floor_committed)` is charged to `elf_charged_bytes`
    /// (FA-04: the bucket teardown + compute + fork read; `vm_charged_bytes` is read
    /// by NEITHER teardown NOR compute → would strand `mem_pinned>0` at exit →
    /// `delete_cgroup` fail-closed forever).
    pub stack_floor_committed: usize,

    /// N3.4: Page-aligned randomized stack ceiling (`<= USER_STACK_TOP`) used by
    /// `stack_grow_floor_from` so `RLIMIT_STACK` is measured from the process's
    /// actual ASLR stack top.
    pub stack_top: usize,

    /// N3.4: User VA of the mapped read-only `vvar` page (`0` before ELF load).
    pub vvar_va: usize,

    /// N3.4: User VA of the mapped read-only executable vDSO ELF page (`0` before ELF load).
    pub vdso_va: usize,

    /// M0-7 item7 SLICE 4: reservation serializing a `try_grow_user_stack` against
    /// siblings, fork, and cgroup migration (the stack-lane twin of
    /// `brk_in_progress`). While set: a sibling grow on the shared `MmState`
    /// early-returns `EAGAIN`; `fork` `EAGAIN`s (no half-applied grow inherited);
    /// `sys_cgroup_attach` `EAGAIN`s (the grow HARD-charges with the Process lock
    /// dropped — migrating mid-grow would snapshot `compute_cgroup_charged_bytes`
    /// and strand the in-flight lane). Cleared on EVERY commit / rollback / abort
    /// path (RAII `StackGrowReservation`) and reset on exec.
    pub stack_grow_in_progress: bool,

    /// R180-19 FIX: address-space fork transaction reservation.
    ///
    /// Set under the shared `MmState` lock only after proving that mmap,
    /// munmap, mprotect, brk, and stack growth have no in-flight transient.
    /// Every PT+metadata mutator checks this flag before arming its own
    /// transient reservation.  Fork may then snapshot `MmState`, drop the lock,
    /// and COW-clone under PT_LOCK without a CLONE_VM sibling changing PTEs or
    /// metadata between those two steps.  Cleared by an RAII guard on every
    /// fork exit.
    pub fork_in_progress: bool,

    /// Cached count and upper-bound PT slot total of live non-PROT_NONE,
    /// non-shared lazy-anon VMAs in `mmap_regions` so `reserve_shared_fault_pt`
    /// and `reclaim_empty_shared_fault_pt_capacity` run in O(1) on hot
    /// `mmap`/`munmap` loops instead of scanning `mmap_regions`.
    pub(crate) lazy_anon_cache_valid: bool,
    pub(crate) lazy_anon_region_count: usize,
    pub(crate) lazy_pt_bound_slots: usize,
}

impl MmState {
    pub fn new(next_mmap_addr: usize) -> Self {
        Self {
            // R186-4 FIX: Initialize with CoreProcess HeapClass for admission control
            mmap_regions: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            shared_regions: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            file_regions: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            elf_segments: None,
            brk_start: 0,
            brk: 0,
            next_mmap_addr,
            vm_charged_bytes: 0,
            lazy_anon_resident_bytes: 0,
            locked_vm_bytes: 0,
            mlockall_flags: 0,
            membarrier_state: 0,
            dumpable: true,
            user_ns: crate::user_namespace::root_user_namespace(),
            elf_charged_bytes: 0,
            pt_charged_bytes: 0,
            // R171-CG1x0 FIX (M2-1 SLICE-0): fresh AS — empty ledger, no inherited
            // basis, authoritative (INVARIANT I' holds: 0 == 0 + 0).
            // R186-4 FIX: Initialize with CoreProcess HeapClass for admission control
            pt_charged_frames: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            shared_fault_pt_frames: mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
            pt_inherited_bytes: 0,
            pt_ledger_authoritative: true,
            brk_pending_growth: 0,
            mprotect_pending_bytes: 0,
            mremap_uncharged_reserve_bytes: 0,
            mremap_lazy_uncharged_reserve_bytes: 0,
            exec_pending_bytes: 0,
            brk_in_progress: false,
            brk_grow_resv_lo: 0,
            brk_grow_resv_hi: 0,
            // M0-7 item7 SLICE 4: no in-flight stack grow, sentinel floor (set at
            // exec image-install commit / copied on fork), no grow reservation.
            stack_grow_pending_bytes: 0,
            stack_floor_committed: 0,
            stack_top: crate::elf_loader::USER_STACK_TOP as usize,
            vvar_va: 0,
            vdso_va: 0,
            stack_grow_in_progress: false,
            fork_in_progress: false,
            lazy_anon_cache_valid: true,
            lazy_anon_region_count: 0,
            lazy_pt_bound_slots: 0,
        }
    }

    /// Install exec's access policy on the address space receiving the image.
    /// For vfork this must run on the detached private mm before publication.
    pub(crate) fn apply_exec_access(
        &mut self,
        at_secure: bool,
        user_ns: &Arc<crate::user_namespace::UserNamespace>,
    ) {
        self.dumpable = !at_secure;
        self.user_ns = Arc::clone(user_ns);
        bump_syscall_slow_event_seq();
        bump_fs_ctx_mutation_seq();
    }

    /// M2-1 SLICE-4a: record `pt_frames` (the intermediate PT/PD frames a
    /// `map_to` / `map_page` call just built for an EAGER mapping) into this
    /// address space's frame-identity ledger and bump `pt_charged_bytes`,
    /// preserving INVARIANT I'
    /// (inherited bytes plus both frame-identity ledgers).
    ///
    /// The caller pairs this with `cgroup::charge_memory_forced(cgroup_id,
    /// pt_frames.len() * 0x1000)` under the SAME `Process -> MmState` lock hold
    /// (the cgroup side-effect stays at the call site, so this method is pure over
    /// `self` and unit-testable). This is the extracted, unit-tested form of the
    /// inline `sys_mmap` Phase-3 fold (kernel/kernel_core/syscall.rs ~7525); the
    /// mmap site KEEPS that fold inline and the two MUST stay in sync (a future
    /// slice may switch mmap to this method once brk/exec also adopt it).
    ///
    /// On ledger-reserve OOM (or the never-firing aliasing safety net) the frames
    /// fall back to the untracked `pt_inherited_bytes` basis: they then reclaim
    /// only at teardown (over-count-safe — restricts the tenant further, never a
    /// `memory.max` bypass), and INVARIANT I' is preserved on EVERY branch.
    pub(crate) fn record_pt_charge(&mut self, pt_frames: &[PhysFrame<Size4KiB>]) {
        let pt_bytes = (pt_frames.len() as u64).saturating_mul(0x1000);
        if pt_bytes == 0 {
            return;
        }
        let ledgered = if self.pt_charged_frames.try_reserve(pt_frames.len()).is_ok() {
            let mut all_fresh = true;
            for f in pt_frames {
                match self
                    .pt_charged_frames
                    .try_insert(f.start_address().as_u64(), ())
                {
                    Ok(None) => {}
                    Ok(Some(_)) => {
                        // A frame the allocator just handed out as is_unused() CANNOT
                        // already be ledgered unless free-after-remove were violated —
                        // a never-firing safety net, NEVER a silent in-place replace.
                        debug_assert!(
                            false,
                            "pt ledger frame aliased — free-after-remove invariant violated"
                        );
                        all_fresh = false;
                    }
                    // Unreachable after a successful try_reserve(len); defensive.
                    Err(_) => {
                        all_fresh = false;
                        break;
                    }
                }
            }
            all_fresh
        } else {
            false
        };
        self.pt_charged_bytes = self.pt_charged_bytes.saturating_add(pt_bytes);
        if ledgered {
            // This AS now authoritatively tracks its own PT charges by frame.
            if !self.pt_ledger_authoritative {
                self.pt_ledger_authoritative = true;
            }
        } else {
            // OOM / aliasing fallback: drop any partial inserts and carry the bytes
            // in the untracked basis so the ledger stays consistent with I' (these
            // frames reclaim wholesale at teardown).
            for f in pt_frames {
                self.pt_charged_frames.remove(&f.start_address().as_u64());
            }
            self.pt_inherited_bytes = self.pt_inherited_bytes.saturating_add(pt_bytes);
        }
    }

    /// Upper bound for tables potentially needed by a contiguous shared VMA.
    pub(crate) fn shared_pt_bound(base: usize, length: usize) -> Option<usize> {
        let last = base.checked_add(length.checked_sub(1)?)?;
        [21, 30, 39].into_iter().try_fold(0usize, |total, shift| {
            total.checked_add((last >> shift) - (base >> shift) + 1)
        })
    }

    /// Process-context admission, before publishing the new mapping/child AS.
    /// Existing identities cover tables retained by other VMAs; live regions
    /// reserve enough additional slots for all remaining first touches.
    pub(crate) fn reserve_shared_fault_pt(
        &mut self,
        new_region: Option<(usize, usize)>,
    ) -> Result<(), ()> {
        self.reserve_shared_fault_pt_extra(new_region, 0)
    }

    #[inline]
    pub(crate) fn invalidate_lazy_anon_cache(&mut self) {
        self.lazy_anon_cache_valid = false;
    }

    #[inline]
    pub(crate) fn reset_lazy_anon_cache_empty(&mut self) {
        self.lazy_anon_region_count = 0;
        self.lazy_pt_bound_slots = 0;
        self.lazy_anon_cache_valid = true;
    }

    #[inline]
    pub(crate) fn note_lazy_anon_inserted(&mut self, base: usize, length: usize) {
        if !self.lazy_anon_cache_valid {
            return;
        }
        if length > 0 {
            if let Some(bound) = Self::shared_pt_bound(base, length) {
                if let Some(next_slots) = self.lazy_pt_bound_slots.checked_add(bound) {
                    self.lazy_anon_region_count += 1;
                    self.lazy_pt_bound_slots = next_slots;
                    return;
                }
            }
            self.lazy_anon_cache_valid = false;
        }
    }

    #[inline]
    pub(crate) fn note_lazy_anon_removed(&mut self, base: usize, length: usize) {
        if !self.lazy_anon_cache_valid {
            return;
        }
        if length > 0 {
            if let Some(bound) = Self::shared_pt_bound(base, length) {
                if self.lazy_anon_region_count > 0 && self.lazy_pt_bound_slots >= bound {
                    self.lazy_anon_region_count -= 1;
                    self.lazy_pt_bound_slots -= bound;
                    return;
                }
            }
            self.lazy_anon_cache_valid = false;
        }
    }

    fn sync_lazy_anon_cache(&mut self) -> Result<(), ()> {
        if self.lazy_anon_cache_valid {
            return Ok(());
        }
        let mut count = 0usize;
        let mut slots = 0usize;
        for (&base, &entry) in self.mmap_regions.iter() {
            if entry.is_lazy_anon() && !entry.is_prot_none() && !entry.is_shared() {
                let length = entry.len();
                if length > 0 {
                    slots = slots
                        .checked_add(Self::shared_pt_bound(base, length).ok_or(())?)
                        .ok_or(())?;
                    count += 1;
                }
            }
        }
        self.lazy_anon_region_count = count;
        self.lazy_pt_bound_slots = slots;
        self.lazy_anon_cache_valid = true;
        Ok(())
    }

    pub(crate) fn reserve_shared_fault_pt_extra(
        &mut self,
        new_region: Option<(usize, usize)>,
        extra_slots: usize,
    ) -> Result<(), ()> {
        self.sync_lazy_anon_cache()?;
        let mut additional = extra_slots
            .checked_add(self.lazy_pt_bound_slots)
            .ok_or(())?;
        for (&base, region) in self.shared_regions.iter() {
            let length = region.page_count.checked_mul(0x1000).ok_or(())?;
            additional = additional
                .checked_add(Self::shared_pt_bound(base, length).ok_or(())?)
                .ok_or(())?;
        }
        if let Some((base, length)) = new_region {
            additional = additional
                .checked_add(Self::shared_pt_bound(base, length).ok_or(())?)
                .ok_or(())?;
        }
        self.shared_fault_pt_frames
            .try_reserve(additional)
            .map_err(|_| ())
    }

    /// #PF commit: no allocation or blocking locks. Conservative reservation
    /// surplus (only possible on refund failure) remains in inherited bytes.
    pub(crate) fn record_shared_fault_pt_charge(
        &mut self,
        frames: &[Option<PhysFrame<Size4KiB>>; 3],
        charged_bytes: u64,
    ) {
        let mut ledgered = 0u64;
        for frame in frames.iter().flatten() {
            if self
                .shared_fault_pt_frames
                .insert_unique_reserved(frame.start_address().as_u64(), ())
                .is_ok()
            {
                ledgered += 0x1000;
            }
        }
        self.pt_charged_bytes = self.pt_charged_bytes.saturating_add(charged_bytes);
        self.pt_inherited_bytes = self
            .pt_inherited_bytes
            .saturating_add(charged_bytes.saturating_sub(ledgered));
        self.pt_ledger_authoritative = true;
    }

    /// Reconcile identities from either allocation path before physical reuse.
    pub(crate) fn reclaim_pt_charges(&mut self, frames: impl Iterator<Item = u64>) -> u64 {
        let mut bytes = 0u64;
        for frame in frames {
            if self.pt_charged_frames.remove(&frame).is_some() {
                bytes += 0x1000;
            }
            if self
                .shared_fault_pt_frames
                .remove_retaining_capacity(&frame)
                .is_some()
            {
                bytes += 0x1000;
            }
        }
        self.reclaim_empty_shared_fault_pt_capacity();
        bytes
    }

    pub(crate) fn reclaim_empty_shared_fault_pt_capacity(&mut self) {
        if !self.shared_regions.is_empty() {
            return;
        }
        let no_lazy_regions = if self.lazy_anon_cache_valid {
            self.lazy_anon_region_count == 0
        } else {
            !self
                .mmap_regions
                .values()
                .any(|entry| entry.is_lazy_anon() && !entry.is_prot_none() && !entry.is_shared())
        };
        if no_lazy_regions {
            self.shared_fault_pt_frames.reclaim_empty_capacity();
        }
    }

    /// R192-RES-2 + LEAD-ROLLBACK-PRUNE-LEDGER-1: account the page tables of a
    /// mapping that failed and was rolled back. Returns `(debit, charge)`: the
    /// caller uncharges `debit` and force-charges `charge` to the current cgroup
    /// under the same `Process -> MmState` hold, and frees `pruned` only after it
    /// (free-after-remove).
    ///
    /// `pruned` are the table frames the rollback detached. One of them can be a
    /// table another operation created and ledgered: mprotect Path B leaves
    /// empty ledgered tables, and between population chunks a sibling's munmap
    /// cannot prune a table this mapping still had leaves in. They are removed
    /// from the ledger here, exactly as munmap does.
    ///
    /// `survivors` counts the frames this mapping's `map_page` calls built and
    /// the rollback did not prune: a sibling mapped next to the range between
    /// chunks, or a PDPT (never pruned). A survivor no longer holds this
    /// mapping's leaves, so a sibling may prune and free it before this commit;
    /// a ledger key could then alias a reused frame. Survivors are charged into
    /// the untracked basis instead: they release at teardown or exec, an
    /// over-count bounded by the edge tables of one failed mapping, never an
    /// under-count. The caller counts them with no lock held
    /// (`populate::count_unpruned`).
    pub(crate) fn settle_failed_populate(
        &mut self,
        pruned: &[PhysFrame<Size4KiB>],
        survivors: usize,
    ) -> (u64, u64) {
        let debit = if self.pt_ledger_authoritative {
            let freed = self.reclaim_pt_charges(pruned.iter().map(|f| f.start_address().as_u64()));
            self.pt_charged_bytes = self.pt_charged_bytes.saturating_sub(freed);
            freed
        } else {
            0
        };
        let charge = (survivors as u64).saturating_mul(0x1000);
        self.pt_charged_bytes = self.pt_charged_bytes.saturating_add(charge);
        self.pt_inherited_bytes = self.pt_inherited_bytes.saturating_add(charge);
        (debit, charge)
    }

    /// M0-7 item7 SLICE 4: the PURE migration-atomic accounting commit for a
    /// successfully-mapped user-stack grow of `grow_size` DATA bytes that lowered
    /// the committed floor to `new_floor`. Called by `try_grow_user_stack` under
    /// the canonical `Process -> MmState` hold (so it lands atomically w.r.t. a
    /// cgroup migration, which snapshots `compute_cgroup_charged_bytes` under the
    /// Process lock — R155-5), and unit-tested directly by the SLICE-4 accounting
    /// self-test.
    ///
    /// FA-04 FIX: the DATA moves from the transient `stack_grow_pending_bytes` lane
    /// into the PERSISTENT `elf_charged_bytes` bucket — the one bucket that
    /// `free_process_resources` (process.rs:4992) AND `compute_cgroup_charged_bytes`
    /// (process.rs:5433) BOTH read, and that the fork child literal inherits
    /// (fork.rs:545). `vm_charged_bytes` (the demand-grow design's original home) is
    /// read by NEITHER, so a grow charged there would strand `mem_pinned>0` at every
    /// stack-growing exit → `delete_cgroup` fail-closed forever. The PT-frame kmem
    /// charge (`charge_memory_forced` + `record_pt_charge`) stays at the call site
    /// (a cgroup side-effect), keeping this method pure over `self`.
    ///
    /// `saturating_sub` on the pending lane is defensive: under the
    /// `stack_grow_in_progress` reservation exactly `grow_size` is in flight, so the
    /// subtract is exact; saturation only ever floors at 0 (never negative).
    pub(crate) fn commit_stack_grow(&mut self, grow_size: u64, new_floor: usize) {
        self.elf_charged_bytes = self.elf_charged_bytes.saturating_add(grow_size);
        self.stack_grow_pending_bytes = self.stack_grow_pending_bytes.saturating_sub(grow_size);
        self.stack_floor_committed = new_floor;
        self.stack_grow_in_progress = false;
    }

    /// RF178-12 FIX: allocation-free commit for a synchronous stack #PF.
    ///
    /// The fault keeps `Process -> MmState` locked from cgroup selection through
    /// PTE publication, so no transient pending lane or deferred identity lookup
    /// is needed. Fault-built page-table frames are intentionally inherited-basis
    /// bytes: the main stack has no munmap lifecycle, so they reclaim wholesale
    /// with the address space. The frame ledger and its capacity stay untouched,
    /// preserving invariant I'.
    pub(crate) fn commit_fault_stack_grow(
        &mut self,
        data_bytes: u64,
        pt_bytes: u64,
        new_floor: usize,
    ) {
        debug_assert_eq!(
            self.stack_grow_pending_bytes, 0,
            "synchronous #PF must not use the migration pending lane"
        );
        self.elf_charged_bytes = self.elf_charged_bytes.saturating_add(data_bytes);
        self.pt_charged_bytes = self.pt_charged_bytes.saturating_add(pt_bytes);
        self.pt_inherited_bytes = self.pt_inherited_bytes.saturating_add(pt_bytes);
        self.stack_floor_committed = new_floor;
        self.stack_grow_in_progress = false;
    }

    // NOTE: the former `clone_for_fork()` helper was removed (next-phase #11).
    // It was dead (zero callers — `fork_inner` builds the child `MmState` by an
    // explicit field-by-field struct literal) and relied on `MmState: Clone`,
    // which no longer exists now that `mmap_regions` is a `FallibleOrderedMap`.
    // The child's regions are cloned fallibly via `FallibleOrderedMap::
    // from_sorted_vec` over a try_reserve'd snapshot, eliminating the OOM-abort.
}

/// 进程控制块（PCB）
///
/// 注意：Process 不实现 Clone，因为 fd_table 包含需可失败复制的 FileDescriptor。
/// 进程复制（fork）通过手动字段复制和 clone_box() 实现。
///
/// # 线程模型
///
/// 在 CLONE_THREAD 模式下，多个 Process 结构体共享同一个 tgid（线程组ID）。
/// - pid: 唯一标识符（Linux 中称为 task）
/// - tid: 等于 pid（Linux 语义）
/// - tgid: 线程组ID（主线程的 pid，所有线程共享）
/// - is_thread: true 表示由 CLONE_THREAD 创建
// ============================================================================
// M0-6: POSIX resource limits (rlimit)
// ============================================================================

/// A single resource limit (soft `rlim_cur` <= hard `rlim_max`).
/// ABI: matches Linux `struct rlimit64` (two u64, no padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RLimit {
    pub rlim_cur: u64,
    pub rlim_max: u64,
}
const _: () = assert!(core::mem::size_of::<RLimit>() == 16);

/// "No limit" sentinel (RLIM64_INFINITY).
pub const RLIM_INFINITY: u64 = u64::MAX;
/// Number of resource-limit slots (Linux RLIMIT_NLIMITS = 16).
pub const RLIMIT_NLIMITS: usize = 16;

// Linux x86-64 resource indices (the ones referenced by name; the array spans 0..16).
pub const RLIMIT_STACK: usize = 3;
pub const RLIMIT_NOFILE: usize = 7;
pub const RLIMIT_MEMLOCK: usize = 8;
pub const RLIMIT_AS: usize = 9;

/// Default resource limits for a freshly-created process.
///
/// NOFILE/STACK track the kernel's ACTUAL caps so the reported soft limit does
/// not lie (NOFILE soft==hard==MAX_FD; STACK soft == the loader's ACTUAL writable
/// stack = `USER_STACK_SIZE - USER_STACK_GUARD_SIZE`, i.e. the reserved window minus
/// the M0-7 permanently-unmapped low guard page). All other limits are RLIM_INFINITY.
/// NOFILE is enforced when reserving or replacing a numeric descriptor; lowering
/// it does not close existing descriptors or revoke already acquired reservations.
/// Other limits retain their existing subsystem-specific/advisory behavior.
/// Issue #109 §3.1: Initialize default POSIX rlimits directly into `dst`
/// without staging `[RLimit; RLIMIT_NLIMITS]` on the caller's stack.
///
/// # Safety
/// `dst` must point to valid, aligned, writable storage for `[RLimit; RLIMIT_NLIMITS]`.
unsafe fn init_default_rlimits_in_place(dst: *mut [RLimit; RLIMIT_NLIMITS]) {
    let inf = RLimit {
        rlim_cur: RLIM_INFINITY,
        rlim_max: RLIM_INFINITY,
    };
    let elem = dst as *mut RLimit;
    for i in 0..RLIMIT_NLIMITS {
        elem.add(i).write(inf);
    }
    elem.add(RLIMIT_NOFILE).write(RLimit {
        rlim_cur: MAX_FD as u64,
        rlim_max: MAX_FD as u64,
    });
    // M0-7 / R172-X-F2: derived from single-sourced mapped floor.
    elem.add(RLIMIT_STACK).write(RLimit {
        rlim_cur: crate::elf_loader::USER_STACK_TOP - crate::elf_loader::user_stack_usable_floor(),
        rlim_max: RLIM_INFINITY,
    });
}

pub fn default_rlimits() -> [RLimit; RLIMIT_NLIMITS] {
    let mut r = core::mem::MaybeUninit::<[RLimit; RLIMIT_NLIMITS]>::uninit();
    // SAFETY: `r` is valid aligned storage and every slot is written.
    unsafe {
        init_default_rlimits_in_place(r.as_mut_ptr());
        r.assume_init()
    }
}

#[cfg(feature = "kcov")]
#[derive(Debug)]
pub(crate) struct TaskKcovState {
    /// The mutex and its Vec must be destroyed before admission is released.
    buffer: Mutex<coverage::CoverageBuffer>,
    _bitmap_charge: HeapCharge,
}

#[cfg(feature = "kcov")]
impl TaskKcovState {
    /// Allocate and account a private, not-yet-published task coverage bitmap.
    pub(crate) fn try_new(size: usize) -> Result<Self, coverage::CoverageAllocError> {
        if size == 0 || size > coverage::KCOV_BUFFER_SIZE {
            return Err(coverage::CoverageAllocError::InvalidSize);
        }
        let estimated = vec_charge_bytes::<u8>(size)
            .map_err(|_| coverage::CoverageAllocError::AllocationFailed)?;
        let mut reservation = try_reserve_heap(HeapClass::Coverage, estimated)
            .map_err(|_| coverage::CoverageAllocError::AllocationFailed)?;
        let buffer = coverage::CoverageBuffer::try_new(size)?;
        let actual = vec_charge_bytes::<u8>(buffer.bitmap_capacity())
            .map_err(|_| coverage::CoverageAllocError::AllocationFailed)?;
        reservation
            .resize(actual)
            .map_err(|_| coverage::CoverageAllocError::AllocationFailed)?;
        let bitmap_charge = reservation.commit().unwrap_or_else(|error| {
            panic!("KCOV bitmap reservation commit corrupt after allocation: {error:?}")
        });
        Ok(Self {
            buffer: Mutex::new(buffer),
            _bitmap_charge: bitmap_charge,
        })
    }
}

/// Zero-heap inline fixed bitmap tracking `FD_CLOEXEC` across `0..MAX_FD` (128 bytes).
///
/// Replaces `AdmittedSet<i32>` inside `FdState` so `dup3(O_CLOEXEC)` / `open(O_CLOEXEC)` /
/// `pipe2(O_CLOEXEC)` + `close()` perform zero heap allocations and zero admission churn.
#[derive(Debug, Clone, Copy)]
pub struct CloexecSet {
    words: [u64; FD_RESERVATION_WORDS],
    len: u16,
}

pub struct CloexecIter<'a> {
    words: &'a [u64; FD_RESERVATION_WORDS],
    word_idx: usize,
    cur: u64,
}

impl Iterator for CloexecIter<'_> {
    type Item = i32;

    #[inline]
    fn next(&mut self) -> Option<i32> {
        while self.cur == 0 {
            if self.word_idx >= FD_RESERVATION_WORDS {
                return None;
            }
            self.cur = self.words[self.word_idx];
            self.word_idx += 1;
        }
        let bit = self.cur.trailing_zeros() as usize;
        self.cur &= self.cur - 1;
        Some(((self.word_idx - 1) * 64 + bit) as i32)
    }
}

impl CloexecSet {
    #[inline]
    pub const fn new() -> Self {
        Self {
            words: [0; FD_RESERVATION_WORDS],
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn contains(&self, fd: &i32) -> bool {
        let fd = *fd;
        if fd < 0 || fd >= MAX_FD {
            return false;
        }
        let idx = fd as usize;
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub fn ensure_capacity_for(
        &mut self,
        _additional: usize,
    ) -> Result<(), mm::AdmittedAllocError> {
        Ok(())
    }

    #[inline]
    pub fn insert_reserved(&mut self, fd: i32) -> Result<bool, ()> {
        if fd < 0 || fd >= MAX_FD {
            return Err(());
        }
        let idx = fd as usize;
        let mask = 1u64 << (idx & 63);
        let word = &mut self.words[idx >> 6];
        if (*word & mask) != 0 {
            return Ok(false);
        }
        *word |= mask;
        self.len += 1;
        Ok(true)
    }

    #[inline]
    pub fn remove(&mut self, fd: &i32) -> bool {
        let fd = *fd;
        if fd < 0 || fd >= MAX_FD {
            return false;
        }
        let idx = fd as usize;
        let mask = 1u64 << (idx & 63);
        let word = &mut self.words[idx >> 6];
        if (*word & mask) == 0 {
            return false;
        }
        *word &= !mask;
        self.len -= 1;
        true
    }

    #[inline]
    pub fn remove_retaining_capacity(&mut self, fd: &i32) -> bool {
        self.remove(fd)
    }

    #[inline]
    pub fn reclaim_empty_capacity(&mut self) {}

    #[inline]
    pub fn clear(&mut self) {
        if self.len != 0 {
            self.words.fill(0);
            self.len = 0;
        }
    }

    #[inline]
    pub fn iter(&self) -> CloexecIter<'_> {
        CloexecIter {
            words: &self.words,
            word_idx: 0,
            cur: 0,
        }
    }
}

/// GAP-5 slice 3 (step 1): file-descriptor table state of one fd table.
///
/// Grouped out of `Process` with no behaviour change: every access still goes
/// through the owning PCB lock. See
/// `docs/review/design/gap-5-slice3-files-handle-design.md`.
#[derive(Debug)]
pub struct FdState {
    /// 文件描述符表（fd -> 描述符）
    ///
    /// fd 0/1/2 分别保留给 stdin/stdout/stderr，新分配从 3 开始
    pub fd_table: AdmittedMap<i32, FileDescriptor>,

    /// R39-4 FIX: 带 FD_CLOEXEC 标记的文件描述符集合
    ///
    /// exec 时会关闭这些 fd，防止敏感句柄泄漏到新程序
    pub cloexec_fds: CloexecSet,

    /// R180-23: FD numbers admitted for an in-progress open transaction but not
    /// yet published in `fd_table`. Fixed bitmap: reservation cannot allocate,
    /// competing allocators skip the slot, and guessed use still observes EBADF.
    pub(crate) fd_reservations: [u64; FD_RESERVATION_WORDS],

    /// Subset of `fd_reservations` whose eventual publication must atomically
    /// install FD_CLOEXEC. Keeping this in fixed storage lets reservation also
    /// pre-grow the admitted set before a mutating VFS operation begins.
    pub(crate) fd_cloexec_reservations: [u64; FD_RESERVATION_WORDS],

    /// `files.max` charges currently held by `fd_reservations`. Kept separate
    /// from the installed-FD count so both invariants remain auditable at exit.
    pub(crate) fd_reservations_charged_count: u64,

    /// J2-7: Running count of open file descriptors this process has charged to
    /// its cgroup's `files.max` budget. Maintained in LOCKSTEP with every
    /// fd_table mutation (allocate_fd +1, remove_fd −1, apply_fd_cloexec −N,
    /// fork/clone batch = N, dup2/dup3 net delta) so it is the AUTHORITATIVE
    /// amount to uncharge at exit — independent of `fd_table.len()`, which can
    /// diverge on a clone-error child that copied fds but failed before the
    /// batch charge. INV-CG-FD: `fds_charged_count == fds this process holds
    /// charged to `charge_cgroup``. The charge belongs to this table (GAP-5
    /// slice 3): today every table is private (CLONE_FILES deep-copies), so
    /// exit-uncharge is unconditional; a shared table must uncharge once, at
    /// last-reference teardown.
    pub fds_charged_count: u64,

    /// GAP-5 slice 3 step 2: the cgroup every `files.max` charge held by this
    /// table (installed plus reserved) is booked against. The charge follows
    /// the table, not the task, so a future shared table keeps one owner. It
    /// is re-pointed only through `Process::set_cgroup_id`, inside the same
    /// Process-locked transaction that migrates the charge.
    pub(crate) charge_cgroup: crate::cgroup::CgroupId,

    /// GAP-5 slice 3 step 2: tasks holding this table. The task whose exit
    /// drops it to zero closes the descriptors and returns the charge; the
    /// others leave the table to their siblings.
    owners: usize,
}

impl FdState {
    fn new() -> Self {
        Self {
            fd_table: AdmittedMap::new(HeapClass::CoreProcess),
            cloexec_fds: CloexecSet::new(),
            fd_reservations: [0; FD_RESERVATION_WORDS],
            fd_cloexec_reservations: [0; FD_RESERVATION_WORDS],
            fd_reservations_charged_count: 0,
            fds_charged_count: 0, // J2-7: no fds charged at construction
            charge_cgroup: 0,
            owners: 1,
        }
    }
}

/// U.S3-B: decrement the CapEntry refcount carried by `desc` (if any) and
/// revoke the capability at refcount 0 in ONE `CapTable` lock acquisition.
/// Leaf: see `Process::decrement_fd_cap`.
fn decrement_fd_cap(cap_table: &CapTable, desc: &dyn FileOps) {
    if let Some(cap_id) = desc.cap_id() {
        let _ = cap_table.decrement_refcount_or_revoke(cap_id);
    }
}

/// GAP-5 slice 3 step 3: one fd table behind its own leaf lock, held as
/// `Process.files: Arc<FilesTable>`. Private to one task today: fork and
/// clone give each child its own table (CLONE_FILES deep-copies until the
/// share branch lands). Lock order: PCB lock -> files lock -> cap-table leaf;
/// the files lock never takes a PCB, scheduler or VFS lock, and no
/// `FileDescriptor` is dropped under it (displaced entries are returned).
#[derive(Debug)]
pub struct FilesTable {
    inner: Mutex<FdState>,
}

impl FilesTable {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(FdState::new()),
        }
    }

    /// Process-context lock. Callers may hold their own PCB lock.
    #[inline]
    pub fn lock(&self) -> spin::MutexGuard<'_, FdState> {
        self.inner.lock()
    }

    /// Reset a uniquely owned `FilesTable` before parking its PCB in the
    /// recycle pool, optionally reinstalling an already-emptied small
    /// `fd_table` backing allocation whose charge belongs to the same parent
    /// `HeapOwner`.
    fn reset_for_recycle(&self, reused_fd_table: Option<AdmittedMap<i32, FileDescriptor>>) {
        let old_fds = {
            let mut state = self.inner.lock();
            let old_fds = core::mem::replace(
                &mut state.fd_table,
                reused_fd_table.unwrap_or_else(|| AdmittedMap::new(HeapClass::CoreProcess)),
            );
            state.cloexec_fds.clear();
            state.fd_reservations.fill(0);
            state.fd_cloexec_reservations.fill(0);
            state.fd_reservations_charged_count = 0;
            state.fds_charged_count = 0;
            state.charge_cgroup = 0;
            state.owners = 1;
            old_fds
        };
        drop(old_fds);
    }
}

impl Default for FilesTable {
    fn default() -> Self {
        Self::new()
    }
}

/// GAP-5 slice 3 step 3: a descriptor borrowed from a locked fd table. It
/// holds the table lock until dropped.
pub struct FdRef<'a> {
    files: spin::MutexGuard<'a, FdState>,
    fd: i32,
}

impl core::ops::Deref for FdRef<'_> {
    type Target = FileDescriptor;

    fn deref(&self) -> &FileDescriptor {
        self.files
            .fd_table
            .get(&self.fd)
            .expect("FdRef outlived its locked descriptor")
    }
}

/// GAP-5 slice 3 step 3: fd-table operations. They run under the table's
/// own lock (`FilesTable::lock`), so a table shared by several tasks is
/// updated atomically; per-task inputs (the RLIMIT_NOFILE bound, the
/// capability table) are passed in by the `Process` wrappers.
impl FdState {
    /// 分配新的文件描述符
    ///
    ///
    /// # Returns
    ///
    /// 成功返回分配的 fd；失败（fd 上限 / `files.max` 拒绝）返回 `Err(desc)`。
    ///
    /// # R170-6 FIX (D2-FD-DROP-UNDER-LOCK)
    ///
    /// On failure the un-installed object is handed BACK to the caller instead
    /// of being dropped inside this `&mut self` (Process-lock-held) scope —
    /// a `FileOps` Drop can re-enter wake paths / foreign Process locks / the
    /// L5 cgroup registry (the R154-3/R155-3 inversion family). The caller
    /// owns the object again and SHOULD let it drop only after releasing the
    /// Process lock (`sys_pipe` does); callers that deliberately keep today's
    /// inline-drop timing are tagged `D2-FD-DROP-UNDER-LOCK` at the call site.
    /// Both failure arms are charge-neutral: the no-slot arm never charged,
    /// and the charge arm's `try_charge_fds` already failed.
    #[inline]
    fn fd_is_reserved(&self, fd: i32) -> bool {
        if !(0..MAX_FD).contains(&fd) {
            return false;
        }
        let fd = fd as usize;
        self.fd_reservations
            .get(fd / 64)
            .is_some_and(|word| word & (1u64 << (fd % 64)) != 0)
    }

    #[inline]
    fn set_fd_reserved(&mut self, fd: i32, reserved: bool) -> bool {
        if !(0..MAX_FD).contains(&fd) {
            return false;
        }
        let fd = fd as usize;
        let Some(word) = self.fd_reservations.get_mut(fd / 64) else {
            return false;
        };
        let mask = 1u64 << (fd % 64);
        let was_reserved = *word & mask != 0;
        if reserved {
            *word |= mask;
        } else {
            *word &= !mask;
        }
        was_reserved
    }

    #[inline]
    fn fd_cloexec_is_reserved(&self, fd: i32) -> bool {
        if !(0..MAX_FD).contains(&fd) {
            return false;
        }
        let fd = fd as usize;
        self.fd_cloexec_reservations
            .get(fd / 64)
            .is_some_and(|word| word & (1u64 << (fd % 64)) != 0)
    }

    #[inline]
    fn set_fd_cloexec_reserved(&mut self, fd: i32, reserved: bool) -> bool {
        if !(0..MAX_FD).contains(&fd) {
            return false;
        }
        let fd = fd as usize;
        let Some(word) = self.fd_cloexec_reservations.get_mut(fd / 64) else {
            return false;
        };
        let mask = 1u64 << (fd % 64);
        let was_reserved = *word & mask != 0;
        if reserved {
            *word |= mask;
        } else {
            *word &= !mask;
        }
        was_reserved
    }

    #[inline]
    fn pending_fd_reservations(&self) -> Option<usize> {
        usize::try_from(self.fd_reservations_charged_count).ok()
    }

    #[inline]
    fn pending_cloexec_reservations(&self) -> usize {
        self.fd_cloexec_reservations
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// Ensure live admitted backing has room for all existing reservations and
    /// one additional publication. No externally visible state is changed.
    fn prepare_fd_reservation_storage(&mut self, cloexec: bool) -> Result<(), ()> {
        let fd_additional = self
            .pending_fd_reservations()
            .ok_or(())?
            .checked_add(1)
            .ok_or(())?;
        self.fd_table
            .ensure_capacity_for(fd_additional)
            .map_err(|_| ())?;

        if cloexec {
            let cloexec_additional = self
                .pending_cloexec_reservations()
                .checked_add(1)
                .ok_or(())?;
            self.cloexec_fds
                .ensure_capacity_for(cloexec_additional)
                .map_err(|_| ())?;
        }
        Ok(())
    }

    #[inline]
    fn remove_fd_entry_preserving_reservations(&mut self, fd: i32) -> Option<FileDescriptor> {
        if self.fd_reservations_charged_count == 0 {
            self.fd_table.remove(&fd)
        } else {
            self.fd_table.remove_retaining_capacity(&fd)
        }
    }

    #[inline]
    fn remove_cloexec_preserving_reservations(&mut self, fd: i32) -> bool {
        if self.cloexec_fds.is_empty() {
            return false;
        }
        if self.pending_cloexec_reservations() == 0 {
            self.cloexec_fds.remove(&fd)
        } else {
            self.cloexec_fds.remove_retaining_capacity(&fd)
        }
    }

    fn initialize_standard_fds(&mut self, limit: i32) -> Result<(), ProcessCreateError> {
        if !self.fd_table.is_empty() || self.fd_reservations_charged_count != 0 {
            return Err(ProcessCreateError::OutOfMemory);
        }
        let descriptors = [true, false, false].map(|readable| {
            FileDescriptor::try_new(ConsoleFile { readable }, HeapClass::CoreProcess)
        });
        if descriptors.iter().any(Result::is_err) {
            return Err(ProcessCreateError::OutOfMemory);
        }
        let mut reserved = 0;
        for expected_fd in 0..3 {
            match self.reserve_fd_from_with_cloexec(0, false, limit) {
                Some(fd) => {
                    assert_eq!(fd, expected_fd);
                    reserved += 1;
                }
                None => {
                    for fd in 0..reserved {
                        assert!(self.cancel_fd_reservation(fd));
                    }
                    return Err(ProcessCreateError::OutOfMemory);
                }
            }
        }
        for (fd, descriptor) in descriptors.into_iter().enumerate() {
            self.commit_reserved_fd(fd as i32, descriptor.expect("prepared console descriptor"));
        }
        Ok(())
    }

    /// F_DUPFD/F_DUPFD_CLOEXEC reservation: choose the lowest free descriptor
    /// at or above `min_fd`, including 0..2 when explicitly requested, while
    /// skipping every in-flight reservation bit.
    fn reserve_fd_from_with_cloexec(
        &mut self,
        min_fd: i32,
        cloexec: bool,
        limit: i32,
    ) -> Option<i32> {
        let fd = self.next_available_fd_from(min_fd, limit)?;
        self.prepare_fd_reservation_storage(cloexec).ok()?;
        crate::cgroup::try_charge_fds(self.charge_cgroup, 1).ok()?;
        let Some(next_reserved_count) = self.fd_reservations_charged_count.checked_add(1) else {
            crate::cgroup::uncharge_fds(self.charge_cgroup, 1);
            return None;
        };
        if self.set_fd_reserved(fd, true) {
            panic!("R180-23: free-FD scan selected an already reserved slot");
        }
        if cloexec && self.set_fd_cloexec_reserved(fd, true) {
            panic!("R180-23: CLOEXEC reservation bit duplicated");
        }
        self.fd_reservations_charged_count = next_reserved_count;
        Some(fd)
    }

    fn commit_reserved_fd(&mut self, fd: i32, desc: FileDescriptor) {
        assert!(
            self.fd_is_reserved(fd) && !self.fd_table.contains_key(&fd),
            "R180-23: invalid or occupied FD reservation at commit"
        );
        let next_reserved_count = self
            .fd_reservations_charged_count
            .checked_sub(1)
            .expect("R180-23: reservation charge underflow at commit");
        let next_installed_count = self
            .fds_charged_count
            .checked_add(1)
            .expect("R180-23: installed FD charge overflow at commit");

        let cloexec = self.fd_cloexec_is_reserved(fd);
        if let Err((_fd, _desc)) = self.fd_table.insert_unique_reserved(fd, desc) {
            // The reservation owns an exact map slot. A failure here is ledger
            // or local-state corruption after an irreversible VFS operation;
            // returning an ordinary error would violate R180-23 atomicity.
            panic!("R180-23: reserved FD backing/identity invariant failed at commit");
        }
        if cloexec {
            match self.cloexec_fds.insert_reserved(fd) {
                Ok(true) => {}
                Ok(false) => panic!("R180-23: stale CLOEXEC marker preceded FD publication"),
                Err(_) => panic!("R180-23: reserved CLOEXEC backing invariant failed at commit"),
            }
        }

        let was_reserved = self.set_fd_reserved(fd, false);
        assert!(
            was_reserved,
            "R180-23: committed FD lost its reservation bit"
        );
        let was_cloexec_reserved = self.set_fd_cloexec_reserved(fd, false);
        assert_eq!(was_cloexec_reserved, cloexec);
        self.fd_reservations_charged_count = next_reserved_count;
        self.fds_charged_count = next_installed_count;
    }

    /// Cancel one reservation and return its files.max credit. Idempotent false
    /// on stale/mismatched tokens so a double-cancel cannot undercharge.
    fn cancel_fd_reservation(&mut self, fd: i32) -> bool {
        if !self.fd_is_reserved(fd) || self.fd_reservations_charged_count == 0 {
            return false;
        }
        if !self.set_fd_reserved(fd, false) {
            return false;
        }
        let _ = self.set_fd_cloexec_reserved(fd, false);
        self.fd_reservations_charged_count -= 1;
        crate::cgroup::uncharge_fds(self.charge_cgroup, 1);
        if self.fd_reservations_charged_count == 0 {
            self.fd_table.reclaim_empty_capacity();
        }
        if self.pending_cloexec_reservations() == 0 {
            self.cloexec_fds.reclaim_empty_capacity();
        }
        true
    }

    /// Installed plus in-flight open charges. Cgroup migration must move both
    /// before changing `cgroup_id`, otherwise reservation Drop would uncharge a
    /// different hierarchy from the one originally charged.
    pub(crate) fn total_fd_charge_count(&self) -> u64 {
        self.fds_charged_count
            .checked_add(self.fd_reservations_charged_count)
            .expect("FD charge accounting overflow")
    }

    /// 移除并返回指定 fd 的描述符
    ///
    /// 关闭文件描述符时使用，描述符的 Drop 会自动处理资源清理
    /// R39-4 FIX: 同时清除 CLOEXEC 标记
    fn remove_fd(&mut self, fd: i32, cap_table: &CapTable) -> Option<FileDescriptor> {
        if fd < 0 || self.fd_is_reserved(fd) {
            return None;
        }
        self.remove_cloexec_preserving_reservations(fd);
        let removed = self.remove_fd_entry_preserving_reservations(fd);
        if removed.is_some() {
            crate::cgroup::uncharge_fds(self.charge_cgroup, 1);
            self.fds_charged_count = self.fds_charged_count.saturating_sub(1);
        }

        // U.S2-α FIX: Revoke CapId on close (refcounted; revoke only at 0).
        // U.S3-B FIX: use the generic `FileOps::cap_id()` accessor instead of a
        // `SocketFile` downcast, so EVERY cap-bearing fd kind (pipes/files in
        // U.S2 SLICE-3+) rides this same last-close revocation without touching
        // this function again. Non-bearing kinds return None (no-op).
        if let Some(ref desc) = removed {
            decrement_fd_cap(cap_table, desc.as_ref());
        }

        removed
    }

    /// R39-4 FIX: 设置或清除指定 fd 的 FD_CLOEXEC 标记
    ///
    /// # Arguments
    /// * `fd` - 文件描述符
    /// * `cloexec` - true 设置 CLOEXEC，false 清除
    fn set_fd_cloexec(&mut self, fd: i32, cloexec: bool) -> Result<(), ()> {
        if self.fd_is_reserved(fd) || !self.fd_table.contains_key(&fd) {
            return Err(());
        }
        if cloexec {
            if self.cloexec_fds.contains(&fd) {
                return Ok(());
            }
            // Do not consume capacity promised to an in-flight O_CLOEXEC open.
            let additional = self
                .pending_cloexec_reservations()
                .checked_add(1)
                .ok_or(())?;
            self.cloexec_fds
                .ensure_capacity_for(additional)
                .map_err(|_| ())?;
            match self.cloexec_fds.insert_reserved(fd) {
                Ok(true) => {}
                Ok(false) => panic!("CLOEXEC marker appeared during locked publication"),
                Err(_) => panic!("prepared CLOEXEC capacity disappeared during publication"),
            }
        } else {
            self.remove_cloexec_preserving_reservations(fd);
        }
        Ok(())
    }

    /// R39-4 FIX: 在 exec 期间关闭所有带 FD_CLOEXEC 的文件描述符
    ///
    /// SECURITY: 防止敏感句柄（如设备、管道）泄漏到 exec 后的新程序。
    /// 这是 POSIX close-on-exec 语义的实现。
    ///
    /// # R169-4 FIX (HIGH, lock inversion): drop CLOEXEC FDs OUTSIDE the lock
    ///
    /// This runs with the Process lock held. The previous version dropped each
    /// removed `FileDescriptor` INLINE (`fd_table.remove(&fd).is_some()`), so a
    /// `SocketFile`'s `Drop` ran under the Process lock → socket `close` →
    /// `wake_all` (re-locks PROCESS_TABLE + a foreign `Process::inner`) and
    /// `uncharge_port_cgroup` (L5 `CGROUP_REGISTRY`). That is exactly the
    /// Process→foreign-PCB lock inversion (R154-3/R155-3) that
    /// `replace_fd_charged` was written to avoid, plus an L5-under-Process-lock
    /// acquire (D1-CGROUP-IRQ-L5). Two concurrent execs each closing a socket
    /// that wakes the other could ABBA-deadlock.
    ///
    /// Drains the close-on-exec descriptors into the caller-provided `removed`
    /// buffer and returns the closed count. The CALLER MUST have pre-reserved
    /// `removed` to at least the current `cloexec_fds.len()` (the exec caller
    /// snapshots that count under this same lock hold, before any irreversible
    /// exec mutation, and fails with ENOMEM if the reservation fails). Because
    /// capacity is guaranteed and the fd table is private here (exec
    /// must unshare a shared table first; GAP-5 slice 3) so nothing adds cloexec marks in between, every
    /// `push` here is infallible and **no `FileDescriptor` is ever dropped
    /// inline under the Process lock** — fully eliminating the lock-inversion
    /// class for the cloexec-on-exec path, with no fatal-OOM residual.
    ///
    /// The `fds_charged_count` decrement is a Process-local field and stays
    /// under the lock; the caller performs the L5 `uncharge_fds` and the actual
    /// descriptor drops AFTER releasing the Process lock. The `cloexec_fds` set
    /// is taken out with `mem::take` (which clears it and lets us iterate it
    /// while mutating `fd_table`), replacing the prior infallible `.collect()`.
    fn take_cloexec_fds_into(
        &mut self,
        removed: &mut Vec<FileDescriptor>,
        cap_table: &CapTable,
    ) -> u64 {
        let cloexec = core::mem::replace(&mut self.cloexec_fds, CloexecSet::new());
        debug_assert!(
            removed.capacity().saturating_sub(removed.len()) >= cloexec.len(),
            "take_cloexec_fds_into: caller under-reserved the cloexec drop buffer"
        );
        let mut closed: u64 = 0;
        for fd in cloexec.iter() {
            if let Some(desc) = self.remove_fd_entry_preserving_reservations(fd) {
                // Stale cloexec entries for already-closed fds contribute 0
                // (remove() == None), so the uncharge count stays exact.
                closed += 1;
                // U.S3-B FIX: decrement the removed fd's cap (revoke at 0).
                // Without this, an fd marked close-on-exec via F_SETFD *after*
                // creation (so its CapEntry never carried CapFlags::CLOEXEC)
                // leaked its refcount at exec — the cap outlived every fd and
                // the slot was permanently lost (TableFull DoS class, since the
                // cap_table SURVIVES exec). Safe under the Process lock: leaf
                // spinlock, plain-data drop (see decrement_fd_cap).
                decrement_fd_cap(cap_table, desc.as_ref());
                // Infallible: the caller pre-reserved enough capacity, so this
                // never reallocates and never drops `desc` inline under the lock.
                removed.push(desc);
            }
        }
        if closed > 0 {
            self.fds_charged_count = self.fds_charged_count.saturating_sub(closed);
        }
        if self.fd_reservations_charged_count == 0 {
            self.fd_table.reclaim_empty_capacity();
        }
        closed
    }

    /// Net-aware dup2/dup3 publication with optional atomic CLOEXEC marking.
    /// Every allocation is prepared before the old descriptor is displaced.
    fn replace_fd_charged_with_cloexec(
        &mut self,
        fd: i32,
        desc: FileDescriptor,
        cloexec: bool,
        limit: i32,
        cap_table: &CapTable,
    ) -> Result<Option<FileDescriptor>, FileDescriptor> {
        if !(0..limit).contains(&fd) || self.fd_is_reserved(fd) {
            return Err(desc);
        }
        let occupied = self.fd_table.contains_key(&fd);
        let had_cloexec = self.cloexec_fds.contains(&fd);
        if !occupied {
            // Net +1 — charge fail-closed BEFORE any mutation.
            let Some(additional) = self
                .pending_fd_reservations()
                .and_then(|pending| pending.checked_add(1))
            else {
                return Err(desc);
            };
            if self.fd_table.ensure_capacity_for(additional).is_err() {
                return Err(desc);
            }
            if crate::cgroup::try_charge_fds(self.charge_cgroup, 1).is_err() {
                return Err(desc);
            }
        }
        if cloexec && !had_cloexec {
            let Some(additional) = self.pending_cloexec_reservations().checked_add(1) else {
                if !occupied {
                    crate::cgroup::uncharge_fds(self.charge_cgroup, 1);
                }
                return Err(desc);
            };
            if self.cloexec_fds.ensure_capacity_for(additional).is_err() {
                if !occupied {
                    crate::cgroup::uncharge_fds(self.charge_cgroup, 1);
                }
                return Err(desc);
            }
        }
        // Occupied → insert returns the old entry (its charge is reused, count
        // unchanged); empty → returns None.
        let displaced = if occupied {
            self.fd_table
                .try_insert(fd, desc)
                .unwrap_or_else(|_| panic!("occupied FD replacement attempted allocation"))
        } else {
            match self.fd_table.insert_unique_reserved(fd, desc) {
                Ok(()) => {
                    self.fds_charged_count = self
                        .fds_charged_count
                        .checked_add(1)
                        .expect("installed FD charge count overflow");
                    None
                }
                Err((_fd, desc)) => {
                    crate::cgroup::uncharge_fds(self.charge_cgroup, 1);
                    return Err(desc);
                }
            }
        };
        if cloexec {
            if !had_cloexec {
                match self.cloexec_fds.insert_reserved(fd) {
                    Ok(true) => {}
                    Ok(false) => panic!("dup CLOEXEC marker appeared without publication"),
                    Err(_) => panic!("prepared dup CLOEXEC slot disappeared during publication"),
                }
            }
        } else {
            self.remove_cloexec_preserving_reservations(fd);
        }
        // U.S3-B FIX: the DISPLACED entry leaves fd_table here without passing
        // through remove_fd, so its cap refcount must be decremented (revoke at
        // 0) or every dup2/dup3 onto an occupied cap-bearing fd leaks a slot
        // (TableFull DoS class). The displaced Box itself is still returned to
        // the caller to DROP outside the Process lock (R155-3) — only the leaf
        // cap accounting happens here.
        if let Some(ref old) = displaced {
            decrement_fd_cap(cap_table, old.as_ref());
        }
        Ok(displaced)
    }

    fn next_available_fd_from(&self, min_fd: i32, limit: i32) -> Option<i32> {
        if !(0..limit).contains(&min_fd) {
            return None;
        }
        let mut fd = min_fd;
        while fd < limit {
            if !self.fd_table.contains_key(&fd) && !self.fd_is_reserved(fd) {
                return Some(fd);
            }
            fd = fd.checked_add(1)?;
        }
        None // 已达到 fd 上限
    }

    /// Count a task that now shares this table (CLONE_FILES).
    pub(crate) fn add_owner(&mut self) {
        self.owners = self
            .owners
            .checked_add(1)
            .expect("GAP-5: fd table owner count overflow");
    }

    /// Drop one owner; true when it was the last.
    fn release_owner(&mut self) -> bool {
        self.owners = self
            .owners
            .checked_sub(1)
            .expect("GAP-5: fd table owner count underflow");
        self.owners == 0
    }

    /// Tasks currently holding this table.
    pub(crate) fn owners(&self) -> usize {
        self.owners
    }

    /// Reserve and publish in one transaction; see `Process::allocate_fd`.
    fn allocate_fd_from_with_cloexec(
        &mut self,
        desc: FileDescriptor,
        min_fd: i32,
        cloexec: bool,
        limit: i32,
    ) -> Result<i32, FileDescriptor> {
        let Some(fd) = self.reserve_fd_from_with_cloexec(min_fd, cloexec, limit) else {
            return Err(desc);
        };
        self.commit_reserved_fd(fd, desc);
        Ok(fd)
    }
}

/// GAP-5 slice 4 G1: state shared by every task of one thread group. The `Arc`
/// identity is the group identity (RF178-35): a tgid is a reusable number.
#[derive(Debug)]
pub struct ThreadGroup {
    /// Threads share the local ceiling and all groups of the host real UID
    /// share an aggregate ceiling. Fork/clone inherit that host principal;
    /// exec and user-namespace changes retain it. Charges pin both after exit.
    pub heap_owner: Arc<mm::heap_admission::HeapOwner>,
    /// R153-3: set by exit_group() before sibling marking begins;
    /// sys_clone(CLONE_THREAD) refuses while it is set.
    pub exiting: AtomicBool,
    /// The leader is killing the other members before exec. Unlike `exiting`
    /// it is cleared again when exec returns.
    exec_draining: AtomicBool,
    /// Tasks of this group present in PROCESS_TABLE, leader included. Changed
    /// only while PROCESS_TABLE is locked.
    members: AtomicUsize,
    /// The group's exit has been reported to the leader's parent.
    parent_notified: AtomicBool,
    /// G7: process-directed pending signals (one bit per signal), visible to
    /// every member. Members claim a bit into their own set before delivery.
    shared_pending: AtomicU64,
    /// N2.6a: bounded FIFO queue of process-directed signal payloads (RT signals
    /// 32..=64 queue multiple instances; standard signals store at most one).
    /// Leaf lock ordered after PCB lock; IRQ paths use `try_lock()` only.
    shared_rt_sigqueue: Mutex<crate::signal::RtSigQueue>,
    /// G8: members that have not begun exiting. Each task leaves exactly once
    /// (`Process.group_live`); the task that takes it to zero is the group's
    /// last live member and runs the process-wide exit work (namespace-init
    /// cascade).
    live: AtomicUsize,
    /// G8 (review D3): counts children of members that became reportable. A
    /// member waiting for children re-reads it under its PCB lock before it
    /// sleeps, so a report between its scan and its sleep is never missed.
    child_events: AtomicU64,
    /// G8 (review D3): members inside a group-wide wait for children; a
    /// report scans for sleeping members only while this is non-zero.
    child_waiters: AtomicUsize,
    /// N2.5: Process group ID (global leader PID; 0 only before birth binding).
    pgid: AtomicUsize,
    /// N2.5: Session ID (global session leader PID; 0 only before birth binding).
    sid: AtomicUsize,
    /// N2.5: True once this process has called `execve(2)` (POSIX `setpgid` EACCES gate).
    has_execed: AtomicBool,
    /// N2.5: True while this process is attached to the console controlling terminal.
    has_ctty: AtomicBool,
    /// N2.5: Bit-packed unreported job-control wait events:
    /// bits 0..8 = unreported stop signal (non-zero => WUNTRACED/WSTOPPED pending),
    /// bit 8     = unreported SIGCONT resume (1 => WCONTINUED pending).
    job_wait_state: core::sync::atomic::AtomicU32,
}

impl ThreadGroup {
    pub fn new() -> Self {
        Self::try_new().expect("thread-group heap owner allocation")
    }

    pub fn try_new() -> Result<Self, mm::HeapAdmissionError> {
        Self::try_new_for_uid(65534)
    }

    fn try_new_for_uid(host_uid: u32) -> Result<Self, mm::HeapAdmissionError> {
        Ok(Self::with_heap_owner(
            mm::heap_admission::HeapOwner::try_new_for_uid(host_uid)?,
        ))
    }

    fn with_heap_owner(heap_owner: Arc<mm::heap_admission::HeapOwner>) -> Self {
        Self {
            heap_owner,
            exiting: AtomicBool::new(false),
            exec_draining: AtomicBool::new(false),
            members: AtomicUsize::new(1),
            parent_notified: AtomicBool::new(false),
            shared_pending: AtomicU64::new(0),
            shared_rt_sigqueue: Mutex::new(crate::signal::RtSigQueue::new()),
            live: AtomicUsize::new(1),
            child_events: AtomicU64::new(0),
            child_waiters: AtomicUsize::new(0),
            pgid: AtomicUsize::new(0),
            sid: AtomicUsize::new(0),
            has_execed: AtomicBool::new(false),
            has_ctty: AtomicBool::new(false),
            job_wait_state: core::sync::atomic::AtomicU32::new(0),
        }
    }

    /// Reset a uniquely owned `ThreadGroup` (whose `heap_owner` has zero live
    /// charges and `strong_count == 1`) back to clean single-member birth state
    /// before parking its PCB in the recycle pool.
    fn reset_for_recycle(&self) {
        self.exiting.store(false, Ordering::Release);
        self.exec_draining.store(false, Ordering::Release);
        self.members.store(1, Ordering::Release);
        self.parent_notified.store(false, Ordering::Release);
        self.shared_pending.store(0, Ordering::Release);
        *self.shared_rt_sigqueue.lock() = crate::signal::RtSigQueue::new();
        self.live.store(1, Ordering::Release);
        self.child_events.store(0, Ordering::Release);
        self.child_waiters.store(0, Ordering::Release);
        self.pgid.store(0, Ordering::Release);
        self.sid.store(0, Ordering::Release);
        self.has_execed.store(false, Ordering::Release);
        self.has_ctty.store(false, Ordering::Release);
        self.job_wait_state.store(0, Ordering::Release);
    }

    // ── N2.5: Process group, session, ctty, and job-control wait ledger ──

    const JOB_WAIT_STOP_MASK: u32 = 0xFF;
    const JOB_WAIT_CONTINUED_BIT: u32 = 1 << 8;

    /// Initialize default PGID/SID to `tgid` if not yet bound (boot/init/standalone PCB).
    #[inline]
    pub(crate) fn init_job_control(&self, tgid: ProcessId) {
        let _ = self
            .pgid
            .compare_exchange(0, tgid, Ordering::AcqRel, Ordering::Acquire);
        let _ = self
            .sid
            .compare_exchange(0, tgid, Ordering::AcqRel, Ordering::Acquire);
    }

    /// POSIX `fork(2)`: inherit parent's PGID, SID, and controlling-terminal
    /// attachment; child starts with `has_execed == false` and no pending wait events.
    pub(crate) fn inherit_job_control(&self, parent: &ThreadGroup) {
        self.pgid.store(parent.pgid(), Ordering::Release);
        self.sid.store(parent.sid(), Ordering::Release);
        self.has_ctty.store(parent.has_ctty(), Ordering::Release);
        self.has_execed.store(false, Ordering::Release);
        self.job_wait_state.store(0, Ordering::Release);
    }

    #[inline]
    pub fn pgid(&self) -> ProcessId {
        self.pgid.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_pgid(&self, pgid: ProcessId) {
        self.pgid.store(pgid, Ordering::Release);
        bump_syscall_slow_event_seq();
    }

    #[inline]
    pub fn sid(&self) -> ProcessId {
        self.sid.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_sid(&self, sid: ProcessId) {
        self.sid.store(sid, Ordering::Release);
    }

    #[inline]
    pub fn has_execed(&self) -> bool {
        self.has_execed.load(Ordering::Acquire)
    }

    #[inline]
    pub fn mark_execed(&self) {
        self.has_execed.store(true, Ordering::Release);
    }

    #[inline]
    pub fn has_ctty(&self) -> bool {
        self.has_ctty.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_has_ctty(&self, attached: bool) {
        self.has_ctty.store(attached, Ordering::Release);
    }

    /// Record an unreported job-control stop (cancels any stale continued flag).
    #[inline]
    pub fn record_stop_event(&self, stop_sig: u8) {
        self.job_wait_state.store(
            (stop_sig as u32) & Self::JOB_WAIT_STOP_MASK,
            Ordering::Release,
        );
    }

    /// Record an unreported job-control continuation (clears any stale stop flag).
    #[inline]
    pub fn record_continue_event(&self) {
        self.job_wait_state
            .store(Self::JOB_WAIT_CONTINUED_BIT, Ordering::Release);
    }

    /// Peek unreported stop signal without consuming it (`WNOWAIT`).
    #[inline]
    pub fn peek_stop_event(&self) -> Option<u8> {
        let sig = (self.job_wait_state.load(Ordering::Acquire) & Self::JOB_WAIT_STOP_MASK) as u8;
        (sig != 0).then_some(sig)
    }

    /// Atomically consume an unreported stop signal (returns `Some(sig)` to at most one waiter).
    pub fn take_stop_event(&self) -> Option<u8> {
        let mut cur = self.job_wait_state.load(Ordering::Acquire);
        loop {
            let sig = (cur & Self::JOB_WAIT_STOP_MASK) as u8;
            if sig == 0 {
                return None;
            }
            let next = cur & !Self::JOB_WAIT_STOP_MASK;
            match self.job_wait_state.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(sig),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Peek unreported `WCONTINUED` event without consuming it (`WNOWAIT`).
    #[inline]
    pub fn peek_continue_event(&self) -> bool {
        (self.job_wait_state.load(Ordering::Acquire) & Self::JOB_WAIT_CONTINUED_BIT) != 0
    }

    /// Atomically consume an unreported `WCONTINUED` event.
    pub fn take_continue_event(&self) -> bool {
        (self
            .job_wait_state
            .fetch_and(!Self::JOB_WAIT_CONTINUED_BIT, Ordering::AcqRel)
            & Self::JOB_WAIT_CONTINUED_BIT)
            != 0
    }

    /// Clear unreported stop/continue events (called on process exit).
    #[inline]
    pub fn clear_job_wait_events(&self) {
        self.job_wait_state.store(0, Ordering::Release);
    }

    /// G8 (review D3): the child-report count a group-wide wait compares
    /// before it sleeps.
    pub(crate) fn child_events(&self) -> u64 {
        self.child_events.load(Ordering::SeqCst)
    }

    /// G8 (review D3): a member starts (`true`) or ends (`false`) a group-wide
    /// wait for children. Start before the first child-report read.
    pub(crate) fn note_child_waiter(&self, waiting: bool) {
        if waiting {
            // lint-fetch-add: allow (bounded by the group's members)
            self.child_waiters.fetch_add(1, Ordering::SeqCst);
        } else {
            let previous = self.child_waiters.fetch_sub(1, Ordering::SeqCst);
            debug_assert!(previous >= 1, "GAP-5 G8: child waiter count underflow");
        }
    }

    /// G8: members that have not begun exiting.
    pub fn live(&self) -> usize {
        self.live.load(Ordering::Acquire)
    }

    /// G8: a member begins exiting; true for the last live member.
    pub(crate) fn leave_live(&self) -> bool {
        let previous = self.live.fetch_sub(1, Ordering::AcqRel);
        assert!(previous >= 1, "GAP-5 G8: live member count underflow");
        previous == 1
    }

    /// G7: the group's process-directed pending set.
    pub fn shared_pending(&self) -> u64 {
        self.shared_pending.load(Ordering::Acquire)
    }

    /// G7: queue a process-directed signal for the whole group.
    pub(crate) fn queue_shared(&self, bit: u64) {
        self.shared_pending.fetch_or(bit, Ordering::AcqRel);
        bump_syscall_slow_event_seq();
    }

    /// G7: drop `mask` from the group set.
    pub(crate) fn discard_shared(&self, mask: u64) {
        self.shared_pending.fetch_and(!mask, Ordering::AcqRel);
    }

    /// G7: take `bit` out of the group set; true for exactly one caller.
    pub(crate) fn claim_shared(&self, bit: u64) -> bool {
        self.shared_pending.fetch_and(!bit, Ordering::AcqRel) & bit != 0
    }

    /// N2.6a: enqueue a process-directed signal with optional `SigInfo` payload.
    /// Real-time signals (`32..=64`) queue FIFO up to `MAX_QUEUED_RT_SIGNALS`;
    /// standard signals store a single coalesced payload if not already pending.
    pub(crate) fn queue_shared_info(
        &self,
        signal: crate::signal::Signal,
        info: Option<crate::signal::SigInfo>,
        fail_on_full: bool,
    ) -> Result<(), crate::signal::SignalError> {
        let mut q = self.shared_rt_sigqueue.lock();
        if let Some(si) = info {
            if signal.is_realtime() {
                if q.push(si).is_err() && fail_on_full {
                    return Err(crate::signal::SignalError::QueueFull);
                }
            } else if (self.shared_pending.load(Ordering::Acquire) & signal.bit()) == 0
                && !q.has_signal(signal)
            {
                let _ = q.push(si);
            }
        }
        self.shared_pending.fetch_or(signal.bit(), Ordering::AcqRel);
        bump_syscall_slow_event_seq();
        Ok(())
    }

    /// N2.6a: claim one instance of `signal` (and its oldest queued `SigInfo`,
    /// if any) from the group set. Keeps the bit set in `shared_pending` if
    /// additional RT instances remain queued.
    pub(crate) fn claim_shared_with_info(
        &self,
        signal: crate::signal::Signal,
    ) -> Option<Option<crate::signal::SigInfo>> {
        let mut q = self.shared_rt_sigqueue.lock();
        if (self.shared_pending.load(Ordering::Acquire) & signal.bit()) == 0 {
            return None;
        }
        let info = q.pop(signal);
        if !q.has_signal(signal) {
            self.shared_pending
                .fetch_and(!signal.bit(), Ordering::AcqRel);
        }
        Some(info)
    }

    /// N2.6a: IRQ-safe non-blocking variant of [`claim_shared_with_info`].
    pub(crate) fn try_claim_shared_with_info_irq(
        &self,
        signal: crate::signal::Signal,
    ) -> Option<Option<crate::signal::SigInfo>> {
        let mut q = self.shared_rt_sigqueue.try_lock()?;
        if (self.shared_pending.load(Ordering::Acquire) & signal.bit()) == 0 {
            return None;
        }
        let info = q.pop(signal);
        if !q.has_signal(signal) {
            self.shared_pending
                .fetch_and(!signal.bit(), Ordering::AcqRel);
        }
        Some(info)
    }

    /// N2.6a: discard all queued instances of `signal` from the group set.
    pub(crate) fn discard_shared_signal(&self, signal: crate::signal::Signal) {
        let mut q = self.shared_rt_sigqueue.lock();
        q.remove_all(signal);
        self.shared_pending
            .fetch_and(!signal.bit(), Ordering::AcqRel);
    }

    /// N2.6a: return claimed group entries matching `mask` back to the group.
    pub(crate) fn return_shared_entries(&self, mask: u64, src: &mut crate::signal::RtSigQueue) {
        let mut q = self.shared_rt_sigqueue.lock();
        src.drain_mask_into(mask, &mut q);
        self.shared_pending.fetch_or(mask, Ordering::AcqRel);
        if mask != 0 {
            bump_syscall_slow_event_seq();
        }
    }

    /// Tasks of this group currently in PROCESS_TABLE.
    pub fn members(&self) -> usize {
        self.members.load(Ordering::Acquire)
    }

    /// No thread may join: the group is exiting, or its leader is draining
    /// the other members for exec. sys_clone(CLONE_THREAD) checks this at
    /// publication under PROCESS_TABLE.
    pub fn closed(&self) -> bool {
        self.exiting.load(Ordering::Acquire) || self.exec_draining.load(Ordering::Acquire)
    }

    /// The leader is ending the other members for exec.
    pub fn exec_draining(&self) -> bool {
        self.exec_draining.load(Ordering::Acquire)
    }

    /// Claim the exec drain. Fails when another drain holds it.
    pub(crate) fn try_begin_exec_drain(&self) -> bool {
        self.exec_draining
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Release a drain claimed by `try_begin_exec_drain`.
    pub(crate) fn end_exec_drain(&self) {
        self.exec_draining.store(false, Ordering::Release);
    }

    /// Count a newly published member. Caller holds PROCESS_TABLE.
    pub(crate) fn join_locked(&self) {
        let previous = self
            .members
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
            .expect("GAP-5 G1: thread group member count overflow");
        assert!(previous >= 1, "GAP-5 G1: thread joined an empty group");
        self.live
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1))
            .expect("GAP-5 G8: live member count overflow");
        bump_syscall_slow_event_seq();
    }

    /// Drop a member removed from PROCESS_TABLE; returns the remaining count.
    /// Caller holds PROCESS_TABLE.
    fn leave_locked(&self) -> usize {
        let previous = self.members.fetch_sub(1, Ordering::AcqRel);
        assert!(
            previous >= 1,
            "GAP-5 G1: thread group member count underflow"
        );
        bump_syscall_slow_event_seq();
        previous - 1
    }

    /// Claim the single report of this group's exit to its parent.
    fn claim_parent_notification(&self) -> bool {
        self.parent_notified
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}

impl Default for ThreadGroup {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
pub struct Process {
    /// 进程ID（唯一标识，也是 Linux 语义中的 tid）
    pub pid: ProcessId,

    /// R106-1 FIX: 进程代际（monotonic generation counter）。
    ///
    /// 每个进程实例获得一个全局唯一、单调递增的 generation 值。
    /// 当 PID 被回收并分配给新进程时，新进程的 generation 不同于旧进程，
    /// 从而防止 IPC allowed_senders 等基于 PID 的授权被新进程继承。
    pub generation: u64,

    /// 线程ID（等于 pid，保持 Linux 兼容性）
    pub tid: ProcessId,

    /// 线程组ID（主线程时等于 pid，子线程时等于主线程的 pid）
    pub tgid: ProcessId,

    /// GAP-5 slice 4 G5: the thread group's id in the shared PID namespace,
    /// cached when a CLONE_THREAD task is created (the leader's namespace
    /// mapping is removed when the leader exits). 0 for a group leader, which
    /// translates its own pid instead.
    pub ns_tgid: ProcessId,

    /// 父进程ID
    pub ppid: ProcessId,

    /// 是否为线程（由 CLONE_THREAD 创建）
    pub is_thread: bool,

    /// 进程名称
    pub name: String,

    /// N4: Canonical/resolved executable path exposed via `/proc/[pid]/exe`.
    /// Allocated once on `execve` and shared via `Arc::clone` across `fork`/`clone`
    /// with zero per-fork heap allocation; cleared in `free_process_resources`.
    pub exe_path: Option<Arc<ExePathEntry>>,

    /// 进程状态
    pub state: ProcessState,

    /// R98-1 FIX: 作业控制停止标志（SIGSTOP/SIGTSTP/SIGTTIN/SIGTTOU）。
    ///
    /// 与 `state` 正交：进程可以同时处于 Blocked/Sleeping 且被 job-control 停止。
    /// 当 `stopped == true` 时，调度器不会选择该进程运行，但其等待队列位置不变，
    /// 避免 SIGSTOP 覆盖 Blocked 状态导致丢失唤醒（H-34）。
    pub stopped: bool,

    /// 挂起的信号位图（1-64）
    pub pending_signals: PendingSignals,

    // ──────────────────────────────────────────────────────────────────────
    // M0 item 5 (sub-slice 1a): user signal-handler delivery state.
    //
    // GAP-5 slice 1: the disposition table is an explicit shared handle
    // (`Arc<SignalTable>`, shared under CLONE_SIGHAND, deep-copied by fork).
    // Lock order PCB -> SignalTable (leaf); IRQ delivery only try-locks it.
    // The blocked mask, pending set and handler scratch state stay PER TASK.
    // ──────────────────────────────────────────────────────────────────────
    /// Per-task blocked-signal mask (signal `n` → bit `1<<(n-1)`). SIGKILL/SIGSTOP
    /// are structurally never set (`apply_sigprocmask` force-clears them).
    pub blocked: u64,
    /// Per-signal disposition table (index = signum-1). Born-clean = all SIG_DFL;
    /// reset to SIG_DFL for caught signals on exec (SIG_IGN preserved).
    /// Shared across a CLONE_SIGHAND group; see `crate::signal::SignalTable`.
    pub sigactions: Arc<crate::signal::SignalTable>,
    /// The blocked mask saved when a handler frame is built; restored by
    /// `rt_sigreturn` from THIS field (never from the user-controlled `uc_sigmask`,
    /// closing a mask-widening SROP). Cleared on exec.
    pub saved_blocked: u64,
    /// M0 #5 (sub-slice 1b-2): SAME-return handler delivery for a syscall that
    /// BLOCKED and resumed. The per-CPU `frame_ptr` (the live kernel-stack
    /// `SyscallFrame`) is ZEROED by `switch_context` on switch-out
    /// (arch/context_switch.rs), so when a blocked syscall resumes, its return-tail
    /// mutable-frame accessor fails-closed and delivery would defer to the NEXT
    /// syscall (the 1b-1 gap → a syscall-free post-EINTR compute-spinner never runs
    /// its handler). These capture the live `(frame_ptr, owner_pid)` binding at THIS
    /// syscall's entry (gated by the any-handler hint) so `maybe_deliver_signal` can
    /// REPUBLISH the per-CPU binding and deliver at the SAME return as the EINTR
    /// wake. The frame VA is per-task-invariant (kernel_stack_top − frame − fpu) and
    /// the kernel stack persists across a block, so a binding captured at this (or a
    /// prior) entry still points at the live frame. Handler SCRATCH: born-clean, NOT
    /// inherited on fork / CLONE_VM, cleared on exec (exactly like `saved_blocked` /
    /// `in_signal_handler`).
    pub saved_frame_ptr: u64,
    /// Owner PID of `saved_frame_ptr` (always this task). Re-validated against
    /// `current_pid()` by the owner-checked mutable accessor after republish, so a
    /// stale/corrupt binding can never redirect another task's frame.
    pub saved_frame_owner: u64,
    /// Nesting guard: true while a handler frame is live (between delivery and
    /// `rt_sigreturn`). Caps slice-1a nested delivery at one (a second deliverable
    /// signal stays pending until `rt_sigreturn` clears this). Cleared on exec.
    /// (The lock-free "any handler installed" fast-path hint is a MONOTONIC GLOBAL,
    /// `signal::any_handler_installed()`, not a per-task field — an AtomicBool inside
    /// this Mutex-guarded struct could not be read lock-free anyway.)
    pub in_signal_handler: bool,

    /// M0-6 poll/select (ppoll/pselect6 TIF_RESTORE_SIGMASK analog): when a
    /// ppoll/pselect6 with a temporary signal mask is interrupted by a signal that
    /// is deliverable ONLY under the caller's ORIGINAL mask, the temporary mask is
    /// LEFT installed (so the just-woken signal is delivered under it at the
    /// dispatcher tail) and the original mask is stashed here. It is restored to
    /// `blocked` either by `maybe_deliver_signal` (as the `saved_blocked` source, so
    /// `rt_sigreturn` lands on the original mask) OR by the dispatcher-tail
    /// `poll_restore_sigmask_tail` on every no-delivery path. `None` = no pending
    /// restore (the common case). Handler-scratch class: born-clean, NOT inherited on
    /// fork/CLONE_VM (stays `None` via `Process::new`), cleared on exec — exactly like
    /// `saved_blocked`.
    pub poll_restore_blocked: Option<u64>,

    /// N2.6a: per-task alternate signal stack (`sigaltstack(2)`). Inherited on
    /// `fork`, disabled on `clone(CLONE_VM)` (without `CLONE_VFORK`) and `execve`.
    pub sigaltstack: crate::signal::SigAltStack,

    /// N2.6a: bounded FIFO queue of per-task / claimed pending signal payloads.
    /// Born empty; not inherited on fork/clone; preserved across execve.
    pub rt_sigqueue: crate::signal::RtSigQueue,

    /// Wave 4: Linux `ptrace(2)` attachment and stop state.
    /// Born clean, NOT inherited on fork/clone (unless tracer-driven); cleared on detach/exit.
    pub tracer_pid: Option<ProcessId>,
    /// Generation of the attached tracer PCB (guards against PID reuse).
    pub tracer_generation: u64,
    /// True only when attachment was authorized via namespaced `CAP_SYS_PTRACE`
    /// (controls whether setuid/setgid exec elevation is permitted while traced).
    pub ptrace_privileged_attach: bool,
    /// Active `PTRACE_O_*` options bitmask.
    pub ptrace_options: u32,
    /// True when attached via `PTRACE_SEIZE` (enables `PTRACE_INTERRUPT`/`PTRACE_LISTEN`).
    pub ptrace_seized: bool,
    /// True when resumed via `PTRACE_SYSCALL` (stop on next syscall entry/exit).
    pub ptrace_syscall_stop: bool,
    /// True when resumed via `PTRACE_SINGLESTEP` (consume `#DB` trap as ptrace SIGTRAP).
    pub ptrace_single_step: bool,
    /// True only when `PTRACE_SINGLESTEP` actually introduced `RFLAGS.TF` (Linux
    /// `TIF_FORCED_TF`), so pre-existing user/`PTRACE_SETREGS` `TF` is preserved.
    pub ptrace_forced_tf: bool,
    /// Pending tracee-side safe-point stop signal (`ATTACH` SIGSTOP, `INTERRUPT`/exec SIGTRAP).
    pub ptrace_request_stop_sig: u8,
    /// Pending `PTRACE_EVENT_*` code for the current/requested ptrace stop (`0` = plain stop).
    pub ptrace_stop_event_code: u8,
    /// Syscall number captured at syscall entry for `PTRACE_GETREGS` `orig_rax`.
    pub ptrace_orig_rax: u64,
    /// True once `ptrace_orig_rax` holds the live in-flight syscall number
    /// (prevents overwriting it after `(*fp).rax` is replaced with `-ENOSYS` or `ret_val`,
    /// while letting a first-time attach capture `(*fp).rax` directly for tasks that
    /// entered a syscall via the fast cache before tracing began).
    pub ptrace_syscall_orig_valid: bool,
    /// Preserved `(syscall_nr, deadline)` for relative timed waits restarted by
    /// `PTRACE_INTERRUPT` under `PTRACE_SYSCALL` so repeated interrupts cannot
    /// postpone timeout expiry indefinitely.
    pub ptrace_restart_deadline: Option<(u64, u64)>,
    /// True while parked in a `PTRACE_SEIZE` job-control group-stop (validates
    /// `PTRACE_LISTEN` even if `SIGCONT` arrived concurrently while stopped).
    pub ptrace_in_group_stop: bool,
    /// True only while parked in a signal-delivery ptrace stop (where an
    /// intercepted signal has already been dequeued or raised and must be
    /// restored if the tracer exits without an explicit resume/detach).
    pub ptrace_in_signal_stop: bool,
    /// True after `PTRACE_LISTEN` leaves a seized tracee awaiting
    /// `SIGCONT` (or `PTRACE_INTERRUPT`) to emit the follow-up `PTRACE_EVENT_STOP`.
    pub ptrace_listening: bool,
    /// Set when `PTRACE_INTERRUPT` arrives while the tracee is already in a
    /// published ptrace stop so a follow-up `PTRACE_EVENT_STOP` is queued when
    /// the current stop resumes.
    pub ptrace_interrupt_pending: bool,
    /// Job-control stop signal (`SIGSTOP`/`SIGTSTP`/`SIGTTIN`/`SIGTTOU`) retained
    /// across `PTRACE_LISTEN` so a subsequent `PTRACE_INTERRUPT` while still
    /// group-stopped reports the original group-stop signal rather than `SIGTRAP`.
    pub ptrace_group_stop_sig: u8,
    /// Last ptrace event message returned by `PTRACE_GETEVENTMSG`.
    pub ptrace_eventmsg: u64,
    /// Signal number associated with the current ptrace stop.
    pub ptrace_stop_sig: u8,
    /// Acknowledged ptrace-stop latch (distinct from job-control `stopped`;
    /// immune to ordinary `SIGCONT` and required for tracer register/resume ops).
    pub ptrace_stopped: bool,
    /// Unconsumed ptrace stop latch reportable via `wait4`/`waitid`.
    pub ptrace_stop_pending: bool,
    /// Monotonic per-tracee sequence bumped each time a new ptrace stop is
    /// published so `wait4`/`waitid` `EFAULT` rollback never restores a stale
    /// stop onto a resumed or newly-stopped tracee.
    pub ptrace_stop_seq: u64,
    /// Independent `(rip, rflags)` overlay separate from `SyscallFrame.{rcx, r11}`:
    /// `Irq` for Ring-3 `#DB`/`#BP`/IRQ stops and `Syscall` when a tracer edits
    /// `RCX`/`R11` independently of `RIP`/`RFLAGS` at a syscall stop (requiring an
    /// `IRETQ` syscall exit rather than `SYSRETQ`).
    pub ptrace_irq_rip_rflags: PtraceRipRflags,
    /// Last 128-byte Linux `siginfo_t` for `PTRACE_GETSIGINFO`/`PTRACE_SETSIGINFO`.
    pub ptrace_siginfo: [u8; 128],
    /// Whether `ptrace_siginfo` holds a valid siginfo payload for the current
    /// stop (false for legacy `PTRACE_ATTACH`/`PTRACE_TRACEME` group stops,
    /// where Linux returns `EINVAL` from `PTRACE_GETSIGINFO`/`PTRACE_SETSIGINFO`).
    pub ptrace_siginfo_valid: bool,
    /// Set when a lock-held ptrace siginfo builder observed credential write
    /// contention so the tracee resolves its real UID (`creds.uid`) outside
    /// the PCB lock before publishing the stop to the tracer.
    pub ptrace_siginfo_uid_pending: bool,
    /// Set when an implicit tracer-exit detach disarms an already-running
    /// `PTRACE_SINGLESTEP` tracee so its next Ring-3 `#DB` trap clears hardware
    /// `RFLAGS.TF` cleanly instead of trapping forever.
    pub ptrace_disarm_tf: bool,
    /// Transient in-flight handoff marker `(tracer_pid, tracer_gen)` held ONLY
    /// while `terminate_process` is enqueuing a non-child `PtraceExitReport`
    /// (before `teardown_done` is published) so concurrent `waitpid` does not
    /// observe spurious `ECHILD` during teardown.
    pub ptrace_exit_tracer: Option<(ProcessId, u64)>,
    /// True while a zombie leader's exit status is still reserved for a
    /// non-child tracer's pending `PtraceExitReport`; cleared (and the natural
    /// parent notified) when the tracer consumes the report or exits.
    pub ptrace_exit_pending_reap: bool,
    /// Real UID captured at process exit for `waitid` `si_uid` even after reap.
    pub exit_uid: u32,
    /// Per-thread signal injected by tracer via `PTRACE_CONT`/`SYSCALL`/`SINGLESTEP`/`DETACH`.
    pub ptrace_injected_sig: Option<crate::signal::Signal>,
    /// Preserved (or `PTRACE_SETSIGINFO`-edited) `SigInfo` paired with `ptrace_injected_sig`.
    pub ptrace_injected_siginfo: Option<crate::signal::SigInfo>,
    /// Overflow preservation slot for a deferred blocked signal when `rt_sigqueue`
    /// is at capacity and `ptrace_injected_sig` must temporarily hold an unblocked
    /// signal restored on `NotCommitted` or implicit tracer-exit detach.
    pub ptrace_deferred_sig: Option<(crate::signal::Signal, crate::signal::SigInfo)>,
    /// Set when `PTRACE_INTERRUPT` unwinds an interruptible wait under
    /// `PTRACE_SYSCALL` so the syscall-exit stop runs first and transparently
    /// restarts the syscall on resume unless the tracer modifies `RAX`/`RIP`.
    pub ptrace_interrupt_restart: bool,
    /// Non-zero signal number (1..=64) when this task terminated due to a fatal
    /// signal rather than normal `_exit`/`exit_group`, carried into `PtraceExitReport`.
    pub term_sig: u8,
    /// Number of currently attached tracees owned by this tracer (used to
    /// pre-reserve one `ptrace_exit_reports` slot per outstanding attachment).
    pub ptrace_attached_count: usize,
    /// Pre-reserved queue of non-child tracee exit reports transferred when the natural
    /// parent reaped a zombie before this tracer called `wait4`/`waitid`.
    pub ptrace_exit_reports: AdmittedVec<PtraceExitReport>,

    /// 进程优先级（静态优先级）
    pub priority: Priority,

    /// 动态优先级（用于调度）
    pub dynamic_priority: Priority,

    /// Linux scheduling policy (`SCHED_OTHER=0`, `SCHED_FIFO=1`, `SCHED_RR=2`,
    /// `SCHED_BATCH=3`, `SCHED_IDLE=5`, `SCHED_DEADLINE=6`).
    pub sched_policy: u32,

    /// Real-time static priority (`1..=99` for `SCHED_FIFO`/`SCHED_RR`, `0` otherwise).
    pub sched_rt_priority: u32,

    /// `SCHED_RESET_ON_FORK` flag: child resets to `SCHED_OTHER` / non-negative nice on fork/clone.
    pub sched_reset_on_fork: bool,

    /// Extended `sched_attr` deadline / util-clamp parameters.
    pub sched_runtime: u64,
    pub sched_deadline: u64,
    pub sched_period: u64,
    pub sched_util_min: u32,
    pub sched_util_max: u32,

    /// E.4 Priority Inheritance: 未应用 PI 的动态优先级基线
    ///
    /// When priority inheritance is active, `dynamic_priority` becomes the effective
    /// priority (min of base and all PI boosts). This field stores the original
    /// priority before any PI modifications were applied.
    pub base_dynamic_priority: Priority,

    /// E.4 Priority Inheritance: 当前的 futex PI 捐赠 (key -> 最高等待者优先级)
    ///
    /// When this task holds a futex and high-priority waiters are blocked on it,
    /// those waiters' priorities are recorded here. The effective priority is
    /// computed as min(base_dynamic_priority, min(all pi_boosts values)).
    pub pi_boosts: crate::fallible_map::FallibleOrderedMap<FutexKey, Priority>,

    /// RF178-8: one capacity slot reserved for the PI futex this task is
    /// currently waiting to inherit. A task can wait on at most one futex, so a
    /// single keyed reservation is sufficient. Other boost insertions preserve
    /// this spare slot, making robust-owner handoff/exit propagation allocation-free.
    pub pi_boost_reservation: Option<FutexKey>,

    /// E.4 Priority Inheritance: 如果阻塞在 futex 上，记录等待的 futex key
    ///
    /// Used for transitive priority inheritance: if A waits on B, and B waits on C,
    /// then A's priority should propagate through to C.
    pub waiting_on_futex: Option<FutexKey>,

    /// 时间片（剩余时间片，单位：毫秒）
    pub time_slice: u32,

    /// CPU上下文
    pub context: Context,

    /// Has this process ever used FPU/SIMD (lazy FPU tracking).
    ///
    /// When false, the FPU state in `context.fx` is default-initialized and
    /// has never been saved from hardware. When true, the state was saved by
    /// the #NM handler and should be restored on next FPU use.
    /// This enables lazy FPU save/restore to skip processes that never use FPU.
    pub fpu_used: bool,

    /// 内核栈指针（栈底）
    pub kernel_stack: VirtAddr,

    /// 内核栈顶（用于 TSS.rsp0）
    pub kernel_stack_top: VirtAddr,

    /// Original buddy block identity for the four-page kernel stack. Deferred
    /// reclaim validates every leaf against this exact base before returning
    /// the order-2 block; deriving identity from mutable PTEs at teardown would
    /// let corruption substitute an unrelated allocation.
    pub(crate) kernel_stack_phys: Option<PhysFrame<Size4KiB>>,

    /// R180-12: callback capacity reserved before this stack was allocated.
    /// Teardown consumes it to enqueue allocation-free deferred reclamation.
    pub(crate) kernel_stack_rcu: Option<crate::rcu::RcuCallbackPermit>,

    /// 用户栈指针（如果是用户进程）
    pub user_stack: Option<VirtAddr>,

    /// 内存空间（页表基址）
    pub memory_space: usize,

    /// H.3 KPTI: 用户页表根（user CR3 / 用户 PML4 物理地址）
    ///
    /// When KPTI dual page tables are active:
    /// - `memory_space` serves as the **kernel CR3** (full kernel + user mappings)
    /// - `user_memory_space` serves as the **user CR3** (user mappings + entry trampoline only)
    ///
    /// When KPTI is disabled (the default), this field is 0 and `memory_space` is
    /// used for both kernel and user modes (identical CR3, zero-overhead skip in
    /// the syscall assembly's `cmp/je` pattern).
    ///
    /// The user PML4 shares user-half page table sub-trees (PML4[0..255]) with the
    /// kernel PML4 — entries point to the same PDPT/PD/PT frames. Only the PML4
    /// root frame itself is privately owned. When freeing, only the root frame is
    /// deallocated (no recursion into shared sub-tables).
    pub user_memory_space: usize,

    /// D3-ARC-MM-SHARED: Shared virtual memory metadata.
    /// Under CLONE_VM, siblings share the same Arc. Under fork, each gets a clone.
    /// Lock ordering: Process → MmState (never reverse).
    pub mm: Arc<OwnerCpuMutex<MmState>>,

    /// GAP-5 slice 3: this task's fd table behind its own leaf lock. Private
    /// today (fork and clone give the child its own table); a CLONE_FILES
    /// share branch would hand siblings the same `Arc`.
    pub files: Arc<FilesTable>,

    /// This task's owner share of `files` was already released by teardown.
    files_released: bool,

    /// M0-6: POSIX resource limits (getrlimit/setrlimit/prlimit64).
    ///
    /// PER-TASK storage (a documented M0 DIVERGENCE from Linux, which shares one
    /// rlimit set per thread group). Inherited by COPY on both fork and clone.
    /// Mostly ADVISORY (see `default_rlimits`). A future thread-group-sharing
    /// slice must NOT silently swap in a mutable Arc without a Process→MmState
    /// lock-ordering review.
    pub rlimits: [RLimit; RLIMIT_NLIMITS],

    /// 能力表（Capability Table，管理进程持有的能力）
    ///
    /// 每个进程拥有独立的能力表。能力表中的条目（CapEntry）包含：
    /// - 对内核对象（文件、端点、Socket 等）的引用
    /// - 权限掩码（只读、读写、执行等）
    /// - 标志（CLOEXEC、CLOFORK 等）
    ///
    /// 使用 Arc 包装以支持 fork 时的高效克隆。
    cap_table: Arc<CapTable>,

    /// 退出码
    pub exit_code: Option<i32>,

    /// R153-3 FIX / GAP-5 slice 4 G1: state shared with CLONE_THREAD siblings.
    ///
    /// `exiting` is set by exit_group() before sibling marking begins;
    /// sys_clone(CLONE_THREAD) checks it so no new thread is created during
    /// exit_group(). `members` and the parent-notification claim drive group
    /// reaping.
    pub thread_group: Arc<ThreadGroup>,

    /// GAP-5 slice 4 G2: this task's fatal outcome (fatal default signal, user
    /// fault, seccomp kill, OOM) ends its whole thread group. Set under this
    /// PCB's lock by the poster; `terminate_process` (process context) marks
    /// the other members. Plain `exit` and exit_group siblings leave it clear.
    pub(crate) group_fatal: bool,
    /// GAP-5 G8: this task still counts in its group's live members; cleared
    /// exactly once when it begins exiting (or is rolled back unscheduled).
    pub(crate) group_live: bool,
    /// GAP-5 G8: a waiter has claimed this zombie for reaping. Several threads
    /// of the parent's group may wait at once; exactly one reports and reaps.
    pub(crate) wait_claimed: AtomicBool,
    /// GAP-5 exec step 2: an exec a non-leader handed to this group leader.
    /// Stored and taken only on the leader; see `publish_exec_handoff`.
    pub(crate) exec_handoff: Option<Box<ExecHandoff>>,
    /// GAP-5 G7: process-directed signals this task moved out of the group set
    /// (`claim_pending`) that are still in its own set. They go back to the
    /// group if this task exits or blocks them before delivering them.
    pub(crate) group_claimed: u64,
    /// GAP-5 G7: the group signals this task was chosen to act on (Linux sets
    /// TIF_SIGPENDING on the chosen thread only; one bit per signal here, so
    /// a choice for one signal never interrupts a wait for another). Only
    /// these group signals interrupt its waits; any member still takes any
    /// group signal at a safe point.
    pub(crate) shared_chosen: u64,

    /// R115-1 FIX: Cross-CPU exit request flag.
    ///
    /// `exit_group()` terminates sibling threads that may be running on other CPUs.
    /// Directly calling `terminate_process()` cross-CPU is unsafe (UAF on kernel
    /// stack/FPU state). Instead, the requesting CPU sets this flag, and the target
    /// consumes it at a safe point (syscall return) to self-terminate.
    pub pending_kill: AtomicBool,

    /// R115-1 FIX: Exit code to use when `pending_kill` is consumed.
    pub pending_exit_code: AtomicI32,

    /// 等待的子进程（Some(0) 表示等待任意子进程，Some(pid) 表示等待特定子进程）
    pub waiting_child: Option<ProcessId>,

    /// N4: For a `CLONE_VFORK` child, the blocked parent PID to wake when this
    /// child either replaces its address space via `execve` or terminates.
    pub vfork_parent: Option<ProcessId>,

    /// N4: For a parent blocked inside `sys_clone(CLONE_VFORK)`, the child PID
    /// whose `execve` or exit will release this parent.
    pub vfork_waiting_child: Option<ProcessId>,

    /// 子进程列表
    pub children: AdmittedVec<ProcessId>,

    /// R158-4 FIX: Reserved child slots not yet committed (prevents concurrent capacity theft).
    pub children_reserved: usize,

    /// R158-4 FIX: Set when reparent_orphans cannot push a child into this process's
    /// children list. Signals sys_wait to perform a PROCESS_TABLE fallback scan.
    pub children_incomplete: bool,

    /// CPU时间统计（毫秒）
    pub cpu_time: u64,

    /// R65-19 FIX: 等待时间计数器（调度器tick数）
    ///
    /// 跟踪进程在就绪队列中等待的时间。当等待时间超过阈值时，
    /// 调度器会提升进程的动态优先级，防止低优先级进程饥饿。
    /// 每次进程被调度运行时重置为0。
    pub wait_ticks: u64,

    /// RF178-3 FIX: Timer epoch already folded into `wait_ticks`. Selection can
    /// scan a queue multiple times per tick; this prevents scan count from
    /// masquerading as elapsed wait time.
    pub wait_age_tick: u64,

    /// CPU亲和性位掩码（bit N = 允许在CPU N上运行）
    ///
    /// 用于SMP调度，限制进程可以运行的CPU集合。
    /// 默认值：0xFFFFFFFFFFFFFFFF（允许在所有CPU上运行）
    /// 位0对应CPU 0，位1对应CPU 1，以此类推。
    pub allowed_cpus: u64,

    /// Cpuset ID for CPU isolation.
    ///
    /// Tasks are restricted to CPUs in their cpuset's mask.
    /// Effective affinity = online_mask ∩ cpuset_mask ∩ allowed_cpus.
    /// Default: CpusetId(0) = root cpuset (all CPUs).
    pub cpuset_id: u32,

    /// 创建时间戳
    pub created_at: u64,

    // ========== 进程凭证 (DAC支持) ==========
    /// R39-3 FIX: 共享凭证结构
    ///
    /// 使用 Arc<SharedCredentials> 实现线程间共享凭证和代际。
    /// CLONE_THREAD 创建的线程共享同一个 Arc，因此 setuid/setgid
    /// 等操作会影响所有同进程的线程（符合 POSIX 语义）。
    /// 普通 fork 会 clone 凭证到新的 Arc。
    credentials: Arc<SharedCredentials>,

    /// KSA-010/014 + GAP-5 slice 2: identity-bound root/cwd and the file
    /// creation mask (new mode = mode & !umask) behind one handle. Shared by
    /// `Arc` under CLONE_FS, deep-copied on fork. Lock order PCB -> handle.
    pub fs: Arc<crate::fs_context::FsContextHandle>,

    // ========== OOM Killer 支持 ==========
    /// Nice 值 (-20 到 19)
    /// 负值表示更高优先级，正值表示更低优先级
    /// 对于 OOM killer：nice 值越高越容易被杀
    pub nice: i32,

    /// OOM 分数调整值 (-1000 到 1000)
    /// -1000 表示完全免疫 OOM killer
    /// 正值增加被杀概率，负值降低被杀概率
    pub oom_score_adj: i32,

    // ========== 堆管理 (brk) — moved to MmState ==========

    // ========== TLS 支持 ==========
    /// FS segment base (用于 TLS)
    pub fs_base: u64,

    /// GS segment base (保留)
    pub gs_base: u64,

    // ========== 线程支持 (musl 初始化需要) ==========
    /// clear_child_tid 指针 (set_tid_address / CLONE_CHILD_CLEARTID)
    /// 进程退出时内核会将此地址处的值设为 0 并执行 futex_wake
    pub clear_child_tid: u64,

    /// set_child_tid 指针 (CLONE_CHILD_SETTID)
    /// clone 时内核会将子线程 tid 写入此地址
    pub set_child_tid: u64,

    /// robust_list 头指针 (set_robust_list)
    /// 用于 robust futex 机制，进程退出时内核会清理持有的 robust mutex
    pub robust_list_head: u64,

    /// robust_list 长度
    pub robust_list_len: usize,

    /// N4.4: Restartable sequences (`rseq(2)`) per-thread registration state.
    /// `rseq_addr == 0` indicates no active registration (fast-path zero-cost check).
    /// Cleared on `fork()`/`clone()` child creation and `execve()`.
    pub rseq_addr: u64,
    pub rseq_len: u32,
    pub rseq_sig: u32,
    pub rseq_last_cpu: u32,

    // ========== F.1: PID Namespace Support ==========
    /// PID namespace membership chain (root -> owning namespace)
    ///
    /// Each entry contains the namespace and the PID as seen from that namespace.
    /// The last entry is the owning (leaf) namespace where the process was created.
    /// Root namespace (level 0) uses global PID directly.
    pub pid_ns_chain: AdmittedVec<crate::pid_namespace::PidNamespaceMembership>,
    exit_pid_identity: crate::pid_namespace::ExitPidIdentity,

    /// PID namespace for children
    ///
    /// When CLONE_NEWPID is used, children are created in a new child namespace.
    /// Otherwise, children inherit this namespace (same as parent's owning namespace).
    pub pid_ns_for_children: crate::pid_namespace::PidNamespaceArc,

    // ========== F.1: Mount Namespace Support ==========
    /// Mount namespace of this process
    ///
    /// All path resolution and mount operations are confined to this namespace.
    /// CLONE_THREAD keeps the same mount namespace; CLONE_NEWNS creates a copy.
    pub mount_ns: Arc<crate::mount_namespace::MountNamespace>,

    /// Mount namespace for children (set by CLONE_NEWNS)
    ///
    /// Children inherit this namespace unless CLONE_NEWNS is requested,
    /// in which case a new namespace copy is created for them.
    pub mount_ns_for_children: Arc<crate::mount_namespace::MountNamespace>,

    // ========== F.1: IPC Namespace Support ==========
    /// IPC namespace of this process
    ///
    /// All IPC resources (message queues, semaphores, shared memory) are
    /// confined to this namespace. CLONE_NEWIPC creates an isolated namespace.
    pub ipc_ns: Arc<crate::ipc_namespace::IpcNamespace>,

    /// IPC namespace for children (set by CLONE_NEWIPC)
    pub ipc_ns_for_children: Arc<crate::ipc_namespace::IpcNamespace>,

    // ========== F.1: Network Namespace Support ==========
    /// Network namespace of this process
    ///
    /// All network operations (sockets, interfaces, routing) are confined
    /// to this namespace. CLONE_NEWNET creates an isolated namespace.
    pub net_ns: Arc<crate::net_namespace::NetNamespace>,

    /// Network namespace for children (set by CLONE_NEWNET)
    pub net_ns_for_children: Arc<crate::net_namespace::NetNamespace>,

    // ========== F.1: User Namespace Support ==========
    /// User namespace of this process
    ///
    /// Provides UID/GID virtualization. Inside a user namespace, a process
    /// can appear as root (uid=0) while being unprivileged on the host.
    /// CLONE_NEWUSER creates an isolated namespace with its own UID/GID mappings.
    pub user_ns: Arc<crate::user_namespace::UserNamespace>,

    /// User namespace for children (set by CLONE_NEWUSER)
    pub user_ns_for_children: Arc<crate::user_namespace::UserNamespace>,

    // ========== F.2: Cgroup v2 Support ==========
    /// Cgroup ID this process belongs to.
    ///
    /// Every process is attached to exactly one cgroup. The root cgroup (id=0)
    /// is the default. Cgroup controllers (CPU/Memory/PIDs) enforce resource
    /// limits based on this membership.
    pub cgroup_id: crate::cgroup::CgroupId,

    /// R171 M2-1 SLICE-1 FIX: true while this task is inside `sys_exec` between the
    /// cgroup snapshot (`exec_cgroup_id` captured under the Process lock) and the
    /// commit/rollback. `sys_exec` HARD-charges the new image's memory to that
    /// snapshot cgroup inside `load_elf` with the Process lock DROPPED (lock-ordering
    /// forbids holding it across the PT work); arming `exec_pending_bytes` only
    /// afterward leaves a window where a concurrent cgroup migration would snapshot
    /// `compute_cgroup_charged_bytes` WITHOUT the in-flight charge and strand it on
    /// the snapshot cgroup (the 4 mem-leg exec KILLs). Both migration front doors
    /// (`sys_cgroup_attach`, cgroupfs `cgroup.procs`) refuse to re-home a task whose
    /// `exec_in_progress` is set (EAGAIN/EBUSY retry, checked under the Process lock
    /// BEFORE `migrate_task`), making the exec charge migration-atomic by mutual
    /// exclusion — no held-Arc, no compute change, no FA-04. Set/cleared ONLY under
    /// the Process lock; a RAII guard clears it on every `sys_exec` exit.
    pub exec_in_progress: bool,

    /// N4: Set on `clone`/`fork` children before `PROCESS_TABLE` insertion so
    /// `procfs` keeps the PID hidden until inherited credentials, namespaces,
    /// and `exe_path` are all installed and `publish_ready_at()` commits it.
    pub procfs_unpublished: bool,

    /// R170-3 FIX: contention-deferred CPU-quota debt (ns) not yet landed on
    /// `cpu_quota_debt_cgid`'s quota windows. `on_clock_tick` folds TICK_NS in
    /// here when `charge_cpu_quota` returns `ContentionDeferred` (which
    /// guarantees NOTHING was accumulated) and passes `TICK_NS + debt` on the
    /// next tick — so induced registry/limits contention DEFERS quota
    /// accounting by a tick instead of silently DROPPING it (the R170-3
    /// cpu.max evasion). Read/written only under the PCB lock. Taken
    /// (read + zero, same critical section) and flushed via
    /// `cgroup::flush_cpu_quota_debt` at every `cgroup_id` re-point
    /// (`sys_cgroup_attach`, cgroupfs `cgroup.procs`) and at
    /// `terminate_process`, so the tag below can never go stale.
    pub cpu_quota_debt_ns: u64,
    /// R170-3 FIX: the cgroup id the deferred debt was accrued against (the
    /// tag). On a tag/cgroup_id mismatch the tick handler drops the debt
    /// defensively rather than mis-charge — unreachable while the three
    /// flush sites above hold.
    pub cpu_quota_debt_cgid: crate::cgroup::CgroupId,

    // ========== Seccomp/Pledge 沙箱 ==========
    /// Seccomp 过滤器状态
    /// 包含 BPF 过滤器栈和 no_new_privs 标志
    pub seccomp_state: SeccompState,

    /// Pledge 状态（可选）
    /// 如果设置，表示进程使用 OpenBSD 风格的 pledge 沙箱
    pub pledge_state: Option<PledgeState>,

    /// R26-3: 标记当前是否正在安装 seccomp 过滤器
    /// 在安装期间拒绝创建新线程，防止 TSYNC 竞态绕过
    pub seccomp_installing: bool,

    /// Issue #109 §4.1: fail-closed atomic fast-path flag indicating whether
    /// this process has any seccomp filter or pledge state installed.
    ///
    /// Writers install rules under `Process` lock BEFORE publishing `true` with
    /// `Ordering::Release` (via `sync_seccomp_or_pledge_flag`); readers observe
    /// with `Ordering::Acquire` so an installed filter/pledge can never be
    /// skipped.
    pub has_seccomp_or_pledge: AtomicBool,

    /// Per-task Linux-aligned Spectre speculation mitigation flags (`SPEC_FLAG_*`):
    /// inherited across `fork`/`clone`, armed by `seccomp`/`pledge` and
    /// `prctl(PR_SET_SPECULATION_CTRL)`, and consumed by the scheduler to drive
    /// per-task `IA32_SPEC_CTRL` (`SSBD`/`STIBP`) and conditional switch `IBPB`.
    pub spec_ctrl_flags: core::sync::atomic::AtomicU8,

    /// RF180-1 FIX: monotonic revision of the committed seccomp filter stack.
    ///
    /// Clone snapshots this value with the filter state, then re-validates it
    /// while holding the parent lock through child policy publication.  A
    /// boolean `seccomp_installing` sample cannot detect an installation that
    /// both starts and completes between two clone snapshots; the revision can.
    pub seccomp_generation: u64,

    // ========== G.1: Observability ==========
    /// Watchdog handle for hung-task detection.
    ///
    /// If set, the scheduler sends heartbeats during context switches.
    /// Unregistered on process termination.
    pub watchdog_handle: Option<WatchdogHandle>,

    /// R169-9 FIX: exactly-once heavy-teardown CLAIM. The IRQ-deferred kill path
    /// may pre-set `state = Zombie` (to mark the halted task non-runnable) BEFORE
    /// the deferred `terminate_process` runs, so `state` can no longer be the
    /// teardown-skip arbiter (doing so skipped teardown entirely — the R169-9
    /// leak). This atomic is: the first `terminate_process` to win
    /// `compare_exchange(false -> true)` runs the heavy teardown; all others
    /// early-return. Strictly stronger than the old `Zombie|Terminated` state
    /// guard for exactly-once, while a pre-set Zombie no longer suppresses it.
    pub teardown_claimed: core::sync::atomic::AtomicBool,

    /// R169-9 FIX: published (Release) when heavy teardown has COMPLETED. A
    /// Zombie is reapable ONLY when this is set — this blocks the reaper
    /// (`wait_process`/`cleanup_zombie`/`sys_wait4`) from freeing the PCB before
    /// the deferred `terminate_process` has actually torn it down (cgroup / pid-ns
    /// / futex / FPU-owner / watchdog), which would strand those charges (BREAK #1).
    pub teardown_done: core::sync::atomic::AtomicBool,

    /// M4-1b: per-PCB socket-wait timeout marker (replaces the global heap
    /// `SocketWaiters.timed_out: BTreeMap` whose `insert` allocated a node in
    /// TIMER-IRQ context — the R151-5 deadlock class). Packed encoding:
    /// `0` == no marker; otherwise `(generation << 1) | 1` (low tag bit makes 0
    /// an unambiguous sentinel). SET (`store(packed, Release)`) strictly BEFORE
    /// `state = Ready`, both inside the SAME held proc-lock critical section, by
    /// the timer-IRQ / inline path that itself performs the Blocked->Ready wake.
    /// CONSUMED by the waiter's own epilogue via `swap(0, AcqRel)` under the proc
    /// lock. The proc-lock release/acquire hand-off — NOT the atomic ordering — is
    /// the marker-before-wake synchronizing edge (every `state` reader holds the
    /// proc lock). Re-zeroed at every wait ENTRY (born-clean), so a marker for one
    /// wait can never surface in the next wait of the same PCB. RESIDUAL: the
    /// `(gen<<1)|1` pack aliases generations differing by exactly 2^63 (top bit
    /// shifted out) — unreachable within a sub-tick consume window.
    pub socket_timeout_marker: AtomicU64,

    /// M4-1b: per-PCB WaitQueue timeout marker — twin of `socket_timeout_marker`
    /// for the `ipc::sync::WaitQueue` path (replaces the per-queue heap
    /// `WaitQueue.timed_out: Mutex<BTreeMap>` whose IRQ `insert` allocated). A
    /// SEPARATE field because the two subsystems own INDEPENDENT, non-comparable
    /// generation counters (socket `next_generation` starts at 1; per-queue
    /// `wait_generation` starts at 0); a task blocks on exactly one primitive so
    /// the two fields are never both live. Same encoding / ordering / entry-clear
    /// contract as `socket_timeout_marker`.
    pub wq_timeout_marker: AtomicU64,

    /// M1-02: the globally-unique sequence (`alloc_wait_seq`) of the timed
    /// `ipc::sync::WaitQueue` wait this PCB is currently blocked in; `0` = none.
    /// STAMPED under the proc lock in the SAME critical section as the
    /// `wq_timeout_marker` entry-clear and `state = Blocked` (so the proc-lock
    /// RELEASE is the publishing edge), and MATCHED by the timer-tick IRQ under the
    /// proc lock (`wq_timeout_wake_by_seq`) to wake EXACTLY this wait WITHOUT
    /// dereferencing the `WaitQueue` — the structural fix for the M1-02 timer-IRQ
    /// use-after-free. Born-clean; cleared to 0 on EVERY wait-exit path. Only ever
    /// read/written under the proc lock, so `Relaxed` access is sufficient (the lock
    /// is the synchronizing edge).
    pub active_wait_seq: AtomicU64,

    /// R172-03 FIX (CONTEXT-SAVE-COMPLETE): a lock-free "this task's `context` is not
    /// yet durable / its kernel stack may still be aliased by an in-flight switch"
    /// gate, composed AND with `state == Ready` by EVERY scheduler claimant
    /// (`select_next_locked` / `steal_one` / `select_next_process` / `pop_ready_process`).
    /// SET (`store(true, Release)`) under the proc lock at every Running->Ready flip of
    /// the running task (`schedule()`, the `on_clock_tick` deferred-preempt flips, and
    /// `sys_yield`), and at the cross-CPU claim itself; CLEARED (`store(false, Release)`)
    /// ONLY after the outgoing register+FPU save has fully completed — deferred to the
    /// NEXT `reschedule_now` entry on the switching CPU (the Linux `finish_task_switch`
    /// model) so the clear can never race the still-in-progress save or alias the old
    /// kernel stack. Accessed lock-free via the PCB's stable address (same discipline as
    /// the timeout markers above), so concurrent readers never need the proc lock.
    pub on_cpu: AtomicBool,
    /// RF178-33: finish-task-switch is clearing `on_cpu` and completing the
    /// corresponding parent wake. Reapers must wait until this handoff clears.
    pub switch_reap_pending: AtomicBool,

    // ========== KCOV (Kernel Code Coverage) ==========
    /// Coverage buffer for fuzzing infrastructure
    ///
    /// When initialized via sys_kcov_init, tracks which code edges were hit
    /// during task execution. Used for coverage-guided fuzzing.
    /// None = coverage not initialized for this task.
    #[cfg(feature = "kcov")]
    kcov: Option<TaskKcovState>,

    /// Aggregate lifetime charge for construction-time shared control blocks
    /// and the retained process-name buffer. The outer PCB Arc has an
    /// independent allocator-owned charge that survives the last strong owner
    /// until the final `ProcessWeak` deallocates the control block (RF180-40).
    /// Declared last so all payload-owned allocations are destroyed before this
    /// payload charge is released.
    _name_heap_charge: Option<HeapCharge>,
    _vfork_mm_heap_charge: Option<HeapCharge>,
    _heap_charge: Option<HeapCharge>,
}

// The fixed charge registry must never be the limiting resource. At this
// conservative lower bound, the CoreProcess byte gate permits at most 1024
// simultaneously live process Arc allocations.
const _: () = assert!(
    core::mem::size_of::<OwnerCpuMutex<Process>>()
        >= HeapClass::CoreProcess.limit_bytes() / PROCESS_ARC_CHARGE_SLOTS
);

impl Process {
    /// Test-profile support for borrowing an owned, unscheduled syscall stack.
    /// Queue nonpublication remains the caller's separately audited obligation.
    #[cfg(feature = "namespace_probe")]
    pub fn owned_probe_stack_bounds(&self) -> Option<(usize, usize)> {
        if self.on_cpu.load(Ordering::Acquire)
            || self.state != ProcessState::Ready
            || self.kernel_stack_phys.is_none()
            || self.kernel_stack_rcu.is_none()
        {
            return None;
        }
        Some((
            self.kernel_stack.as_u64() as usize,
            self.kernel_stack_top.as_u64() as usize,
        ))
    }
    /// Prune stale wait entries without losing the fallback for an incomplete
    /// children list. True requests a full-table retry once the list is empty.
    pub(crate) fn prune_stale_wait_children(&mut self, stale: &[ProcessId]) -> bool {
        self.children.retain(|pid| !stale.contains(pid));
        self.children.is_empty() && self.children_incomplete
    }

    /// Wake a child waiter under its PCB lock. Both exit notification and the
    /// scheduler's final switch-out handoff must obey the same global-PID filter.
    /// A caller kicks the scheduler only after releasing its locks.
    pub fn wake_for_child_exit(&mut self, child_pid: ProcessId, now_tick: u64) -> bool {
        if self.state != ProcessState::Blocked
            || (self.waiting_child != Some(0) && self.waiting_child != Some(child_pid))
        {
            return false;
        }
        self.enter_ready_at(now_tick);
        self.waiting_child = None;
        true
    }

    /// N4: Wake a parent blocked inside `sys_clone(CLONE_VFORK)` once `child_pid`
    /// has detached via `execve` or terminated.
    pub fn wake_for_vfork_done(&mut self, child_pid: ProcessId, now_tick: u64) -> bool {
        if self.vfork_waiting_child != Some(child_pid) {
            return false;
        }
        self.vfork_waiting_child = None;
        if self.state == ProcessState::Blocked {
            self.enter_ready_at(now_tick);
            true
        } else {
            false
        }
    }

    /// Wait identity is independent of mutable namespace maps and survives exit.
    pub(crate) fn wait_pid_in_namespace(
        &self,
        namespace: &crate::pid_namespace::PidNamespaceArc,
    ) -> Option<ProcessId> {
        let id = namespace.id().raw();
        self.pid_ns_chain
            .iter()
            .find(|member| member.ns.id().raw() == id)
            .map(|member| member.pid)
            .or_else(|| self.exit_pid_identity.pid_in(id))
    }

    /// 创建新进程
    ///
    /// 默认以root权限运行（uid=0, gid=0），umask为标准0o022
    pub fn new(pid: ProcessId, ppid: ProcessId, name: String, priority: Priority) -> Self {
        let mm = Arc::new(OwnerCpuMutex::new(MmState::new(
            security::randomized_mmap_base(DEFAULT_MMAP_BASE),
        )));
        let cap_table = Arc::new(CapTable::new());
        let thread_group = Arc::new(
            ThreadGroup::try_new_for_uid(if ppid == 0 {
                0
            } else {
                mm::heap_admission::current_host_uid().unwrap_or(65534)
            })
            .expect("process UID heap owner"),
        );
        let files = Arc::new(FilesTable::new());
        let sigactions = Arc::new(crate::signal::SignalTable::new());
        let fs = Arc::new(crate::fs_context::FsContextHandle::new(
            crate::fs_context::FsContextState::default(),
            0o022,
        ));
        let credentials = Arc::new(SharedCredentials::new(Credentials::with_ids(
            65534, 65534, 65534, 65534,
        )));
        Self::new_with_allocations(
            pid,
            ppid,
            name,
            priority,
            mm,
            cap_table,
            thread_group,
            files,
            sigactions,
            fs,
            credentials,
            None,
        )
    }

    /// R180-7: construct a production PCB as one fallible admission
    /// transaction. Every allocator request is preceded by a conservative byte
    /// reservation; failure drops all private allocations and rolls the ledger
    /// back before the PCB can enter `PROCESS_TABLE`.
    pub fn try_new_pcb(
        pid: ProcessId,
        ppid: ProcessId,
        name: ProcessNameSnapshot,
        priority: Priority,
    ) -> Result<ProcessArc, ProcessCreateError> {
        Self::try_new_pcb_inner(pid, ppid, name, priority, true)
    }

    /// Internal constructor allowing child-creation paths (`ppid != 0`, whose
    /// `cap_table` is immediately replaced by `fork` or `clone`) to avoid
    /// allocating and immediately dropping 64-slot capability vectors.
    fn try_new_pcb_inner(
        pid: ProcessId,
        ppid: ProcessId,
        name: ProcessNameSnapshot,
        priority: Priority,
        prealloc_cap_slots: bool,
    ) -> Result<ProcessArc, ProcessCreateError> {
        let process_arc_bytes = arc_charge_bytes::<OwnerCpuMutex<Process>>()
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let mut fixed_total = 0usize;
        for bytes in [
            arc_charge_bytes::<OwnerCpuMutex<MmState>>(),
            arc_charge_bytes::<ThreadGroup>(),
            arc_charge_bytes::<FilesTable>(),
            arc_charge_bytes::<crate::signal::SignalTable>(),
            arc_charge_bytes::<crate::fs_context::FsContextHandle>(),
            arc_charge_bytes::<SharedCredentials>(),
        ] {
            let bytes = bytes.map_err(|_| ProcessCreateError::OutOfMemory)?;
            fixed_total = fixed_total
                .checked_add(bytes)
                .ok_or(ProcessCreateError::OutOfMemory)?;
        }
        let estimated_name = vec_charge_bytes::<u8>(name.as_str().len())
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let estimated_total = fixed_total
            .checked_add(estimated_name)
            .ok_or(ProcessCreateError::OutOfMemory)?;
        let mut reservation = try_reserve_heap(HeapClass::CoreProcess, estimated_total)
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        // Reserve the outer Arc independently before any allocation. Its charge
        // is transferred to ProcessArcAllocator and therefore follows the
        // control block through the final Weak drop instead of the PCB payload.
        let process_arc_reservation = try_reserve_heap(HeapClass::CoreProcess, process_arc_bytes)
            .map_err(|_| ProcessCreateError::OutOfMemory)?;

        // RF180-17 FIX: no process-name allocation precedes admission.
        let mut owned_name = String::new();
        owned_name
            .try_reserve_exact(name.as_str().len())
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let actual_total = fixed_total
            .checked_add(
                vec_charge_bytes::<u8>(owned_name.capacity())
                    .map_err(|_| ProcessCreateError::OutOfMemory)?,
            )
            .ok_or(ProcessCreateError::OutOfMemory)?;
        if actual_total != estimated_total {
            reservation
                .resize(actual_total)
                .map_err(|_| ProcessCreateError::OutOfMemory)?;
        }
        owned_name.push_str(name.as_str());

        // Fork/clone children (`!prealloc_cap_slots`, `ppid != 0`) unconditionally
        // overwrite `child.mm` from the parent before publication; skip the
        // `GLOBAL_RNG` / ChaCha20 call for a discarded placeholder `next_mmap_addr`.
        let initial_mmap_base = if prealloc_cap_slots {
            security::randomized_mmap_base(DEFAULT_MMAP_BASE)
        } else {
            DEFAULT_MMAP_BASE
        };
        let mm = Arc::try_new(OwnerCpuMutex::new(MmState::new(initial_mmap_base)))
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let cap_table = if prealloc_cap_slots {
            CapTable::try_new_arc().map_err(|_| ProcessCreateError::OutOfMemory)?
        } else {
            CapTable::try_new_empty_arc().map_err(|_| ProcessCreateError::OutOfMemory)?
        };
        let thread_group = Arc::try_new(
            ThreadGroup::try_new_for_uid(if ppid == 0 {
                0
            } else {
                mm::heap_admission::current_host_uid().unwrap_or(65534)
            })
            .map_err(|_| ProcessCreateError::OutOfMemory)?,
        )
        .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let files = Arc::try_new(FilesTable::new()).map_err(|_| ProcessCreateError::OutOfMemory)?;
        let sigactions = crate::signal::SignalTable::try_new_arc()
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let fs = Arc::try_new(crate::fs_context::FsContextHandle::new(
            if prealloc_cap_slots {
                crate::fs_context::FsContextState::default()
            } else {
                crate::fs_context::FsContextState::empty()
            },
            0o022,
        ))
        .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let credentials = Arc::try_new(SharedCredentials::new(Credentials::with_ids(
            65534, 65534, 65534, 65534,
        )))
        .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let payload_charge = reservation
            .commit()
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let process_arc_charge = process_arc_reservation
            .commit()
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let allocator = ProcessArcAllocator::try_install(process_arc_charge).map_err(|charge| {
            drop(charge);
            ProcessCreateError::OutOfMemory
        })?;
        // Issue #109 §3.1: Allocate the outer `Arc<MaybeUninit<OwnerCpuMutex<Process>>>`
        // BEFORE initializing `Process`, then initialize every field directly in
        // place on the heap. Because every fallible operation has already
        // succeeded above, the in-place initialization below is strictly
        // infallible and error paths can never drop uninitialized memory.
        let mut uninit_arc = match Arc::try_new_uninit_in(allocator) {
            Ok(arc) => arc,
            Err(_) => {
                allocator.cancel_failed_allocation();
                return Err(ProcessCreateError::OutOfMemory);
            }
        };
        let slot = Arc::get_mut(&mut uninit_arc).expect("freshly allocated ProcessArc is unique");
        // SAFETY: `slot` points to valid, aligned, uniquely owned uninitialized
        // storage for `OwnerCpuMutex<Process>`, and both `OwnerCpuMutex::init_in_place`
        // and `Process::init_with_allocations_in_place` infallibly initialize
        // every field before `assume_init()`.
        unsafe {
            OwnerCpuMutex::init_in_place(slot.as_mut_ptr(), |proc_ptr| {
                Self::init_with_allocations_in_place(
                    proc_ptr,
                    pid,
                    ppid,
                    owned_name,
                    priority,
                    mm,
                    cap_table,
                    thread_group,
                    files,
                    sigactions,
                    fs,
                    credentials,
                    Some(payload_charge),
                );
            });
            Ok(uninit_arc.assume_init())
        }
    }

    /// RF180-40 executable proof for the outer process Arc's exact accounting
    /// lifetime. The PCB payload and every payload-owned allocation disappear
    /// with the last strong reference, but a procfs-style Weak must keep the Arc
    /// control block and its independent charge live until that Weak is dropped.
    pub fn run_arc_lifetime_self_test() {
        let before = mm::heap_class_snapshot(HeapClass::CoreProcess);
        let outer_bytes = arc_charge_bytes::<OwnerCpuMutex<Process>>()
            .expect("RF180-40 process Arc charge must be representable");
        let process = Self::try_new_pcb(
            0x180_4001,
            1,
            ProcessNameSnapshot::from_parts("rf180-40-process-arc", ""),
            120,
        )
        .expect("RF180-40 process Arc fixture");
        let weak: ProcessWeak = Arc::downgrade(&process);

        drop(process);
        let after_strong = mm::heap_class_snapshot(HeapClass::CoreProcess);
        assert_eq!(after_strong.reserved_bytes, before.reserved_bytes);
        assert_eq!(
            after_strong.committed_bytes,
            before
                .committed_bytes
                .checked_add(outer_bytes)
                .expect("RF180-40 snapshot arithmetic"),
            "RF180-40 final Weak must retain exactly the outer Arc charge"
        );
        assert!(weak.upgrade().is_none());

        drop(weak);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::CoreProcess),
            before,
            "RF180-40 final Weak drop must deallocate then release admission"
        );
    }

    /// RF186 review-fix regression for the opaque capability-table broker.
    /// Both fixtures remain private and unpublished. A table authority from a
    /// different PCB and an authorization token from a different credential
    /// identity must each fail before LSM mediation or slot reservation.
    pub fn run_capability_authority_binding_self_test() {
        let primary = Process::new(
            0x186_5003,
            1,
            String::from("rf186-cap-authority-primary"),
            120,
        );
        let foreign = Process::new(
            0x186_5004,
            1,
            String::from("rf186-cap-authority-foreign"),
            120,
        );
        let primary_authority = primary.capability_table_authority();
        let foreign_authority = foreign.capability_table_authority();

        let primary_credentials = primary.shared_credentials();
        let control = primary
            .prepare_capability_allocation_authorized(
                &primary_authority,
                primary_credentials.begin_authorization(),
            )
            .expect("correctly bound capability authority control");
        let cancelled_control_id = control.cap_id();
        drop(control);
        assert_eq!(primary.capability_count(), 0);

        let wrong_table = primary.prepare_capability_allocation_authorized(
            &foreign_authority,
            primary_credentials.begin_authorization(),
        );
        assert!(
            matches!(wrong_table, Err(SyscallError::EPERM)),
            "capability broker accepted authority for a different table"
        );

        let foreign_credentials = foreign.shared_credentials();
        let wrong_identity = primary.prepare_capability_allocation_authorized(
            &primary_authority,
            foreign_credentials.begin_authorization(),
        );
        assert!(
            matches!(wrong_identity, Err(SyscallError::EPERM)),
            "capability broker accepted authorization for a different credential identity"
        );

        assert_eq!(primary.capability_count(), 0);
        assert_eq!(foreign.capability_count(), 0);
        // RF186-23 FIX: dropping the sole control reservation must reclaim the
        // empty table. The two rejected broker calls must consume neither a
        // slot nor a generation, so the first successful recovery regrows at
        // index 0 with exactly the next identity generation.
        let recovered = primary
            .prepare_capability_allocation_authorized(
                &primary_authority,
                primary_credentials.begin_authorization(),
            )
            .expect("rejected mismatches must not consume capability capacity");
        let recovered_id = recovered.cap_id();
        assert_eq!(
            recovered_id.index(),
            0,
            "sole reservation cancellation must reclaim empty capability backing"
        );
        assert_eq!(
            recovered_id.generation(),
            cancelled_control_id
                .generation()
                .checked_add(1)
                .expect("RF186 capability generation must be incrementable"),
            "rejected capability authorities must not consume generations"
        );
        assert_ne!(recovered_id, cancelled_control_id);
        drop(recovered);
        assert_eq!(primary.capability_count(), 0);
    }

    /// RF180-17 FIX: publish an already-admitted name with no allocation or
    /// recoverable failure in exec's post-PONR commit window.
    pub fn commit_prepared_name(&mut self, prepared: PreparedProcessName) {
        let old_bytes = vec_charge_bytes::<u8>(self.name.capacity())
            .expect("live process-name capacity charge must be representable");
        let PreparedProcessName { name, reservation } = prepared;
        let new_charge = reservation.commit().expect("prepared process-name charge");
        let old = core::mem::replace(&mut self.name, name);
        drop(old);
        if let Some(old_charge) = self._name_heap_charge.replace(new_charge) {
            drop(old_charge);
        } else {
            self._heap_charge
                .as_mut()
                .expect("production PCB charge")
                .release_after_deallocation(old_bytes)
                .expect("initial process-name charge");
        }
    }

    /// N4: Return the current `/proc/[pid]/exe` path (or `""` before first path execve).
    #[inline]
    pub fn exe_path_str(&self) -> &str {
        self.exe_path.as_ref().map(|e| e.as_str()).unwrap_or("")
    }

    /// N4: Publish an already-admitted `/proc/[pid]/exe` path with no allocation
    /// or recoverable failure inside exec's post-PONR commit window. Returns any
    /// displaced `Arc<ExePathEntry>` so the caller drops it outside the PCB lock.
    pub fn commit_prepared_exe_path(
        &mut self,
        prepared: Option<PreparedExePath>,
    ) -> Option<Arc<ExePathEntry>> {
        let next = prepared.map(|PreparedExePath { entry }| entry);
        core::mem::replace(&mut self.exe_path, next)
    }

    /// N4: Replace a shared `CLONE_VM` `MmState` with a newly admitted private
    /// `MmState` when a `CLONE_VFORK` child executes `execve`. Returns the
    /// displaced shared `Arc` so the caller can drop it outside the PCB lock.
    pub fn commit_detached_mm(
        &mut self,
        new_mm: Arc<OwnerCpuMutex<MmState>>,
        reservation: HeapReservation,
    ) -> Arc<OwnerCpuMutex<MmState>> {
        let new_charge = reservation.commit().expect("prepared detached mm charge");
        let displaced = core::mem::replace(&mut self.mm, new_mm);
        if let Some(old_charge) = self._vfork_mm_heap_charge.replace(new_charge) {
            drop(old_charge);
        }
        displaced
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_allocations(
        pid: ProcessId,
        ppid: ProcessId,
        name: String,
        priority: Priority,
        mm: Arc<OwnerCpuMutex<MmState>>,
        cap_table: Arc<CapTable>,
        thread_group: Arc<ThreadGroup>,
        files: Arc<FilesTable>,
        sigactions: Arc<crate::signal::SignalTable>,
        fs: Arc<crate::fs_context::FsContextHandle>,
        credentials: Arc<SharedCredentials>,
        heap_charge: Option<HeapCharge>,
    ) -> Self {
        let mut slot = core::mem::MaybeUninit::<Self>::uninit();
        // SAFETY: `slot` is valid aligned storage and `init_with_allocations_in_place`
        // infallibly initializes every field of `Process`.
        unsafe {
            Self::init_with_allocations_in_place(
                slot.as_mut_ptr(),
                pid,
                ppid,
                name,
                priority,
                mm,
                cap_table,
                thread_group,
                files,
                sigactions,
                fs,
                credentials,
                heap_charge,
            );
            slot.assume_init()
        }
    }

    /// Issue #109 §3.1: Infallibly initialize every field of `Process` directly
    /// into `dst` without staging a `Process` temporary on the caller's stack.
    ///
    /// # Safety
    /// `dst` must point to valid, aligned, writable storage for `Process`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn init_with_allocations_in_place(
        dst: *mut Self,
        pid: ProcessId,
        ppid: ProcessId,
        name: String,
        priority: Priority,
        mm: Arc<OwnerCpuMutex<MmState>>,
        cap_table: Arc<CapTable>,
        thread_group: Arc<ThreadGroup>,
        files: Arc<FilesTable>,
        sigactions: Arc<crate::signal::SignalTable>,
        fs: Arc<crate::fs_context::FsContextHandle>,
        credentials: Arc<SharedCredentials>,
        heap_charge: Option<HeapCharge>,
    ) {
        use core::ptr::addr_of_mut;

        // Compile-time exhaustiveness guard: fails to compile if any field is
        // added to `Process` without being initialized below. Never called.
        let _exhaustiveness_guard = |p: Process| {
            let Process {
                pid: _,
                generation: _,
                tid: _,
                tgid: _,
                ns_tgid: _,
                ppid: _,
                is_thread: _,
                name: _,
                exe_path: _,
                state: _,
                stopped: _,
                pending_signals: _,
                blocked: _,
                sigactions: _,
                saved_blocked: _,
                saved_frame_ptr: _,
                saved_frame_owner: _,
                in_signal_handler: _,
                poll_restore_blocked: _,
                sigaltstack: _,
                rt_sigqueue: _,
                tracer_pid: _,
                tracer_generation: _,
                ptrace_privileged_attach: _,
                ptrace_options: _,
                ptrace_seized: _,
                ptrace_syscall_stop: _,
                ptrace_single_step: _,
                ptrace_forced_tf: _,
                ptrace_request_stop_sig: _,
                ptrace_stop_event_code: _,
                ptrace_orig_rax: _,
                ptrace_syscall_orig_valid: _,
                ptrace_restart_deadline: _,
                ptrace_in_group_stop: _,
                ptrace_in_signal_stop: _,
                ptrace_listening: _,
                ptrace_interrupt_pending: _,
                ptrace_group_stop_sig: _,
                ptrace_eventmsg: _,
                ptrace_stop_sig: _,
                ptrace_stopped: _,
                ptrace_stop_pending: _,
                ptrace_stop_seq: _,
                ptrace_irq_rip_rflags: _,
                ptrace_siginfo: _,
                ptrace_siginfo_valid: _,
                ptrace_siginfo_uid_pending: _,
                ptrace_disarm_tf: _,
                ptrace_exit_tracer: _,
                ptrace_exit_pending_reap: _,
                exit_uid: _,
                ptrace_injected_sig: _,
                ptrace_injected_siginfo: _,
                ptrace_deferred_sig: _,
                ptrace_interrupt_restart: _,
                term_sig: _,
                ptrace_attached_count: _,
                ptrace_exit_reports: _,
                priority: _,
                dynamic_priority: _,
                base_dynamic_priority: _,
                pi_boosts: _,
                pi_boost_reservation: _,
                waiting_on_futex: _,
                time_slice: _,
                context: _,
                fpu_used: _,
                kernel_stack: _,
                kernel_stack_top: _,
                kernel_stack_phys: _,
                kernel_stack_rcu: _,
                user_stack: _,
                memory_space: _,
                user_memory_space: _,
                mm: _,
                files: _,
                files_released: _,
                rlimits: _,
                cap_table: _,
                exit_code: _,
                thread_group: _,
                group_fatal: _,
                group_live: _,
                wait_claimed: _,
                exec_handoff: _,
                group_claimed: _,
                shared_chosen: _,
                pending_kill: _,
                pending_exit_code: _,
                waiting_child: _,
                vfork_parent: _,
                vfork_waiting_child: _,
                children: _,
                children_reserved: _,
                children_incomplete: _,
                cpu_time: _,
                wait_ticks: _,
                wait_age_tick: _,
                allowed_cpus: _,
                cpuset_id: _,
                created_at: _,
                credentials: _,
                fs: _,
                nice: _,
                sched_policy: _,
                sched_rt_priority: _,
                sched_reset_on_fork: _,
                sched_runtime: _,
                sched_deadline: _,
                sched_period: _,
                sched_util_min: _,
                sched_util_max: _,
                oom_score_adj: _,
                fs_base: _,
                gs_base: _,
                clear_child_tid: _,
                set_child_tid: _,
                robust_list_head: _,
                robust_list_len: _,
                rseq_addr: _,
                rseq_len: _,
                rseq_sig: _,
                rseq_last_cpu: _,
                pid_ns_chain: _,
                exit_pid_identity: _,
                pid_ns_for_children: _,
                mount_ns: _,
                mount_ns_for_children: _,
                ipc_ns: _,
                ipc_ns_for_children: _,
                net_ns: _,
                net_ns_for_children: _,
                user_ns: _,
                user_ns_for_children: _,
                cgroup_id: _,
                exec_in_progress: _,
                procfs_unpublished: _,
                cpu_quota_debt_ns: _,
                cpu_quota_debt_cgid: _,
                seccomp_state: _,
                pledge_state: _,
                seccomp_installing: _,
                has_seccomp_or_pledge: _,
                spec_ctrl_flags: _,
                seccomp_generation: _,
                watchdog_handle: _,
                teardown_claimed: _,
                teardown_done: _,
                socket_timeout_marker: _,
                wq_timeout_marker: _,
                active_wait_seq: _,
                on_cpu: _,
                switch_reap_pending: _,
                #[cfg(feature = "kcov")]
                    kcov: _,
                _name_heap_charge: _,
                _vfork_mm_heap_charge: _,
                _heap_charge: _,
            } = p;
        };

        addr_of_mut!((*dst).pid).write(pid);
        addr_of_mut!((*dst).generation).write(NEXT_GENERATION.fetch_add(1, Ordering::SeqCst)); // lint-fetch-add: allow (generation counter)
        addr_of_mut!((*dst).tid).write(pid); // tid == pid (Linux 语义)
        addr_of_mut!((*dst).tgid).write(pid); // 主线程时 tgid == pid
        addr_of_mut!((*dst).ns_tgid).write(0);
        addr_of_mut!((*dst).ppid).write(ppid);
        addr_of_mut!((*dst).is_thread).write(false);
        addr_of_mut!((*dst).name).write(name);
        addr_of_mut!((*dst).exe_path).write(None);
        addr_of_mut!((*dst).state).write(ProcessState::Ready);
        addr_of_mut!((*dst).stopped).write(false); // R98-1 FIX: Job-control stop flag starts cleared
        addr_of_mut!((*dst).pending_signals).write(PendingSignals::new());
        // M0 item 5: signal-handler state born clean (no handlers, empty mask,
        // no live handler frame).
        addr_of_mut!((*dst).blocked).write(0);
        addr_of_mut!((*dst).sigactions).write(sigactions);
        addr_of_mut!((*dst).saved_blocked).write(0);
        // M0 #5 (1b-2): no live syscall-frame binding at birth.
        addr_of_mut!((*dst).saved_frame_ptr).write(0);
        addr_of_mut!((*dst).saved_frame_owner).write(0);
        addr_of_mut!((*dst).in_signal_handler).write(false);
        // M0-6 poll/select: no pending ppoll/pselect6 sigmask restore at birth.
        addr_of_mut!((*dst).poll_restore_blocked).write(None);
        // N2.6a: alternate signal stack disabled and RT queue empty at birth.
        addr_of_mut!((*dst).sigaltstack).write(crate::signal::SigAltStack::disabled());
        addr_of_mut!((*dst).rt_sigqueue).write(crate::signal::RtSigQueue::new());
        // Wave 4: ptrace state starts detached/clean.
        addr_of_mut!((*dst).tracer_pid).write(None);
        addr_of_mut!((*dst).tracer_generation).write(0);
        addr_of_mut!((*dst).ptrace_privileged_attach).write(false);
        addr_of_mut!((*dst).ptrace_options).write(0);
        addr_of_mut!((*dst).ptrace_seized).write(false);
        addr_of_mut!((*dst).ptrace_syscall_stop).write(false);
        addr_of_mut!((*dst).ptrace_single_step).write(false);
        addr_of_mut!((*dst).ptrace_forced_tf).write(false);
        addr_of_mut!((*dst).ptrace_request_stop_sig).write(0);
        addr_of_mut!((*dst).ptrace_stop_event_code).write(0);
        addr_of_mut!((*dst).ptrace_orig_rax).write(0);
        addr_of_mut!((*dst).ptrace_syscall_orig_valid).write(false);
        addr_of_mut!((*dst).ptrace_restart_deadline).write(None);
        addr_of_mut!((*dst).ptrace_in_group_stop).write(false);
        addr_of_mut!((*dst).ptrace_in_signal_stop).write(false);
        addr_of_mut!((*dst).ptrace_listening).write(false);
        addr_of_mut!((*dst).ptrace_interrupt_pending).write(false);
        addr_of_mut!((*dst).ptrace_group_stop_sig).write(0);
        addr_of_mut!((*dst).ptrace_eventmsg).write(0);
        addr_of_mut!((*dst).ptrace_stop_sig).write(0);
        addr_of_mut!((*dst).ptrace_stopped).write(false);
        addr_of_mut!((*dst).ptrace_stop_pending).write(false);
        addr_of_mut!((*dst).ptrace_stop_seq).write(0);
        addr_of_mut!((*dst).ptrace_irq_rip_rflags).write(PtraceRipRflags::None);
        addr_of_mut!((*dst).ptrace_siginfo).write([0u8; 128]);
        addr_of_mut!((*dst).ptrace_siginfo_valid).write(false);
        addr_of_mut!((*dst).ptrace_siginfo_uid_pending).write(false);
        addr_of_mut!((*dst).ptrace_disarm_tf).write(false);
        addr_of_mut!((*dst).ptrace_exit_tracer).write(None);
        addr_of_mut!((*dst).ptrace_exit_pending_reap).write(false);
        addr_of_mut!((*dst).exit_uid).write(0);
        addr_of_mut!((*dst).ptrace_injected_sig).write(None);
        addr_of_mut!((*dst).ptrace_injected_siginfo).write(None);
        addr_of_mut!((*dst).ptrace_deferred_sig).write(None);
        addr_of_mut!((*dst).ptrace_interrupt_restart).write(false);
        addr_of_mut!((*dst).term_sig).write(0);
        addr_of_mut!((*dst).ptrace_attached_count).write(0);
        addr_of_mut!((*dst).ptrace_exit_reports).write(AdmittedVec::new(HeapClass::CoreProcess));
        addr_of_mut!((*dst).priority).write(priority);
        addr_of_mut!((*dst).dynamic_priority).write(priority);
        addr_of_mut!((*dst).base_dynamic_priority).write(priority); // E.4 PI: starts same as dynamic_priority
        addr_of_mut!((*dst).socket_timeout_marker).write(AtomicU64::new(0)); // M4-1b: born-clean
        addr_of_mut!((*dst).wq_timeout_marker).write(AtomicU64::new(0)); // M4-1b: born-clean
        addr_of_mut!((*dst).active_wait_seq).write(AtomicU64::new(0)); // M1-02: born-clean
        addr_of_mut!((*dst).on_cpu).write(AtomicBool::new(false)); // R172-03: born off-CPU
        addr_of_mut!((*dst).switch_reap_pending).write(AtomicBool::new(false));
        addr_of_mut!((*dst).pi_boosts).write(crate::fallible_map::FallibleOrderedMap::new());
        addr_of_mut!((*dst).pi_boost_reservation).write(None);
        addr_of_mut!((*dst).waiting_on_futex).write(None); // E.4 PI: not waiting on any futex
        addr_of_mut!((*dst).time_slice).write(calculate_time_slice(priority));
        Context::init_in_place(addr_of_mut!((*dst).context));
        addr_of_mut!((*dst).fpu_used).write(false); // Lazy FPU: process hasn't used FPU yet
        addr_of_mut!((*dst).kernel_stack).write(VirtAddr::new(0));
        addr_of_mut!((*dst).kernel_stack_top).write(VirtAddr::new(0));
        addr_of_mut!((*dst).kernel_stack_phys).write(None);
        addr_of_mut!((*dst).kernel_stack_rcu).write(None);
        addr_of_mut!((*dst).user_stack).write(None);
        addr_of_mut!((*dst).memory_space).write(0);
        addr_of_mut!((*dst).user_memory_space).write(0);
        addr_of_mut!((*dst).mm).write(mm);
        addr_of_mut!((*dst).files).write(files);
        addr_of_mut!((*dst).files_released).write(false);
        init_default_rlimits_in_place(addr_of_mut!((*dst).rlimits)); // M0-6: POSIX resource limits

        addr_of_mut!((*dst).cap_table).write(cap_table);
        addr_of_mut!((*dst).exit_code).write(None);
        // N2.5: bind default PGID/SID to `pid` (fork overwrites with parent's PGID/SID).
        thread_group.init_job_control(pid);
        if pid == 1 {
            thread_group.set_has_ctty(true);
            console_tty_init_root_session(1);
        }
        addr_of_mut!((*dst).thread_group).write(thread_group);
        addr_of_mut!((*dst).group_fatal).write(false);
        addr_of_mut!((*dst).group_live).write(true);
        addr_of_mut!((*dst).wait_claimed).write(AtomicBool::new(false));
        addr_of_mut!((*dst).exec_handoff).write(None);
        addr_of_mut!((*dst).group_claimed).write(0);
        addr_of_mut!((*dst).shared_chosen).write(0);
        addr_of_mut!((*dst).pending_kill).write(AtomicBool::new(false));
        addr_of_mut!((*dst).pending_exit_code).write(AtomicI32::new(0));
        addr_of_mut!((*dst).waiting_child).write(None);
        addr_of_mut!((*dst).vfork_parent).write(None);
        addr_of_mut!((*dst).vfork_waiting_child).write(None);
        addr_of_mut!((*dst).children).write(AdmittedVec::new(HeapClass::CoreProcess));
        addr_of_mut!((*dst).children_reserved).write(0);
        addr_of_mut!((*dst).children_incomplete).write(false);
        addr_of_mut!((*dst).cpu_time).write(0);
        // R170-3: no deferred quota debt at birth.
        addr_of_mut!((*dst).cpu_quota_debt_ns).write(0);
        addr_of_mut!((*dst).cpu_quota_debt_cgid).write(0);
        addr_of_mut!((*dst).wait_ticks).write(0); // R65-19 FIX: Initialize starvation counter
        addr_of_mut!((*dst).wait_age_tick).write(crate::get_ticks());
        addr_of_mut!((*dst).allowed_cpus).write(0xFFFFFFFFFFFFFFFF); // SMP: Allow on all CPUs
        addr_of_mut!((*dst).cpuset_id).write(0); // Root cpuset (all CPUs)
        addr_of_mut!((*dst).created_at).write(time::current_timestamp_ms());
        // R101-1 FIX: Default to unprivileged nobody (uid=65534) credentials.
        addr_of_mut!((*dst).credentials).write(credentials);
        addr_of_mut!((*dst).fs).write(fs);
        // OOM killer 支持 - 默认中立设置
        addr_of_mut!((*dst).nice).write(0);
        addr_of_mut!((*dst).sched_policy).write(0);
        addr_of_mut!((*dst).sched_rt_priority).write(0);
        addr_of_mut!((*dst).sched_reset_on_fork).write(false);
        addr_of_mut!((*dst).sched_runtime).write(0);
        addr_of_mut!((*dst).sched_deadline).write(0);
        addr_of_mut!((*dst).sched_period).write(0);
        addr_of_mut!((*dst).sched_util_min).write(0);
        addr_of_mut!((*dst).sched_util_max).write(1024);
        addr_of_mut!((*dst).oom_score_adj).write(0);
        // TLS 支持
        addr_of_mut!((*dst).fs_base).write(0);
        addr_of_mut!((*dst).gs_base).write(0);
        // 线程支持 (musl 初始化)
        addr_of_mut!((*dst).clear_child_tid).write(0);
        addr_of_mut!((*dst).set_child_tid).write(0);
        addr_of_mut!((*dst).robust_list_head).write(0);
        addr_of_mut!((*dst).robust_list_len).write(0);
        addr_of_mut!((*dst).rseq_addr).write(0);
        addr_of_mut!((*dst).rseq_len).write(0);
        addr_of_mut!((*dst).rseq_sig).write(0);
        addr_of_mut!((*dst).rseq_last_cpu).write(u32::MAX);
        // F.1: PID namespace - default to root namespace
        addr_of_mut!((*dst).pid_ns_chain).write(AdmittedVec::new(HeapClass::CoreProcess));
        addr_of_mut!((*dst).exit_pid_identity)
            .write(crate::pid_namespace::ExitPidIdentity::empty());
        addr_of_mut!((*dst).pid_ns_for_children)
            .write(crate::pid_namespace::ROOT_PID_NAMESPACE.clone());
        // F.1: Mount namespace - default to root mount namespace
        addr_of_mut!((*dst).mount_ns).write(crate::mount_namespace::ROOT_MNT_NAMESPACE.clone());
        addr_of_mut!((*dst).mount_ns_for_children)
            .write(crate::mount_namespace::ROOT_MNT_NAMESPACE.clone());
        // F.1: IPC namespace - default to root IPC namespace
        addr_of_mut!((*dst).ipc_ns).write(crate::ipc_namespace::ROOT_IPC_NAMESPACE.clone());
        addr_of_mut!((*dst).ipc_ns_for_children)
            .write(crate::ipc_namespace::ROOT_IPC_NAMESPACE.clone());
        // F.1: Network namespace - default to root network namespace
        addr_of_mut!((*dst).net_ns).write(crate::net_namespace::ROOT_NET_NAMESPACE.clone());
        addr_of_mut!((*dst).net_ns_for_children)
            .write(crate::net_namespace::ROOT_NET_NAMESPACE.clone());
        // F.1: User namespace - default to root user namespace
        addr_of_mut!((*dst).user_ns).write(crate::user_namespace::ROOT_USER_NAMESPACE.clone());
        addr_of_mut!((*dst).user_ns_for_children)
            .write(crate::user_namespace::ROOT_USER_NAMESPACE.clone());
        // F.2: Cgroup v2 - default to root cgroup
        addr_of_mut!((*dst).cgroup_id).write(0);
        // R171 M2-1 SLICE-1: not mid-exec at construction.
        addr_of_mut!((*dst).exec_in_progress).write(false);
        addr_of_mut!((*dst).procfs_unpublished).write(false);
        // Seccomp/Pledge 沙箱 (默认无限制)
        addr_of_mut!((*dst).seccomp_state).write(SeccompState::new());
        addr_of_mut!((*dst).pledge_state).write(None);
        // R26-3: seccomp 安装状态标志
        addr_of_mut!((*dst).seccomp_installing).write(false);
        // Issue #109 §4.1: no seccomp/pledge filters installed at birth.
        addr_of_mut!((*dst).has_seccomp_or_pledge).write(AtomicBool::new(false));
        addr_of_mut!((*dst).spec_ctrl_flags).write(core::sync::atomic::AtomicU8::new(0));
        // RF180-1: no committed filter installations at process birth.
        addr_of_mut!((*dst).seccomp_generation).write(0);
        // G.1: Watchdog not registered until process starts running
        addr_of_mut!((*dst).watchdog_handle).write(None);
        // R169-9: teardown bookkeeping starts unclaimed / not-done.
        addr_of_mut!((*dst).teardown_claimed).write(core::sync::atomic::AtomicBool::new(false));
        addr_of_mut!((*dst).teardown_done).write(core::sync::atomic::AtomicBool::new(false));
        // KCOV: coverage not initialized at birth
        #[cfg(feature = "kcov")]
        addr_of_mut!((*dst).kcov).write(None);
        addr_of_mut!((*dst)._name_heap_charge).write(None);
        addr_of_mut!((*dst)._vfork_mm_heap_charge).write(None);
        addr_of_mut!((*dst)._heap_charge).write(heap_charge);
    }

    #[cfg(feature = "kcov")]
    #[inline]
    pub(crate) fn task_kcov_initialized(&self) -> bool {
        self.kcov.is_some()
    }

    /// Install a fully allocated private KCOV state exactly once.
    ///
    /// Returning the rejected owner lets the syscall drop its bitmap and heap
    /// charge after releasing the PCB lock.
    #[cfg(feature = "kcov")]
    pub(crate) fn install_task_kcov(
        &mut self,
        state: TaskKcovState,
    ) -> Result<usize, TaskKcovState> {
        if self.kcov.is_some() {
            return Err(state);
        }
        self.kcov = Some(state);
        Ok(task_kcov_switch_token(self))
    }

    /// R180-23: reserve an FD number and its hierarchical `files.max` charge
    /// before a VFS call is allowed to create or truncate anything. The fixed
    /// bitmap mutation is allocation-free and competing FD operations skip the
    /// number until commit or cancellation.
    pub fn reserve_fd(&mut self) -> Option<i32> {
        self.reserve_fd_with_cloexec(false)
    }

    /// Reserve an FD and, when requested, an admitted CLOEXEC publication slot
    /// before any VFS/socket/pipe side effect. Both insertions are allocation-
    /// free at commit, and cancellation releases the files.max credit exactly.
    pub fn reserve_fd_with_cloexec(&mut self, cloexec: bool) -> Option<i32> {
        self.reserve_fd_from_with_cloexec(0, cloexec)
    }

    fn initialize_standard_fds(&mut self) -> Result<(), ProcessCreateError> {
        let limit = self.effective_fd_limit();
        self.files.lock().initialize_standard_fds(limit)
    }

    /// F_DUPFD/F_DUPFD_CLOEXEC reservation: choose the lowest free descriptor
    /// at or above `min_fd`, including 0..2 when explicitly requested, while
    /// skipping every in-flight reservation bit.
    pub fn reserve_fd_from_with_cloexec(&mut self, min_fd: i32, cloexec: bool) -> Option<i32> {
        let limit = self.effective_fd_limit();
        self.files
            .lock()
            .reserve_fd_from_with_cloexec(min_fd, cloexec, limit)
    }

    /// Publish a descriptor into a previously reserved slot. This consumes the
    /// existing cgroup charge; no second files.max admission occurs.
    pub fn install_reserved_fd(
        &mut self,
        fd: i32,
        desc: FileDescriptor,
    ) -> Result<(), FileDescriptor> {
        self.commit_reserved_fd(fd, desc);
        Ok(())
    }

    /// Publish a descriptor into a slot reserved by `reserve_fd*`.
    pub(crate) fn commit_reserved_fd(&mut self, fd: i32, desc: FileDescriptor) {
        self.files.lock().commit_reserved_fd(fd, desc)
    }

    /// Cancel one reservation and return its files.max credit. Idempotent false
    /// on stale/mismatched tokens so a double-cancel cannot undercharge.
    pub fn cancel_fd_reservation(&mut self, fd: i32) -> bool {
        self.files.lock().cancel_fd_reservation(fd)
    }

    /// Installed plus in-flight open charges. Cgroup migration must move both
    /// before changing `cgroup_id`, otherwise reservation Drop would uncharge a
    /// different hierarchy from the one originally charged.
    pub fn total_fd_charge_count(&self) -> u64 {
        self.files.lock().total_fd_charge_count()
    }

    /// Re-point cgroup membership. The caller has already moved every movable
    /// charge (including `total_fd_charge_count`) to `cgroup_id` under this
    /// Process lock, so the fd table's charge owner moves in the same step.
    /// A shared table is never re-pointed: cgroup migration is refused while
    /// the address space (and so any CLONE_FILES table) is shared.
    pub fn set_cgroup_id(&mut self, cgroup_id: crate::cgroup::CgroupId) {
        self.cgroup_id = cgroup_id;
        self.files.lock().charge_cgroup = cgroup_id;
        bump_syscall_slow_event_seq();
    }

    /// Cgroup that owns this task's `files.max` charges.
    pub fn fd_charge_cgroup(&self) -> crate::cgroup::CgroupId {
        self.files.lock().charge_cgroup
    }

    pub fn allocate_fd(&mut self, desc: FileDescriptor) -> Result<i32, FileDescriptor> {
        self.allocate_fd_with_cloexec(desc, false)
    }

    /// Allocate and atomically publish an FD plus its optional CLOEXEC marker.
    pub fn allocate_fd_with_cloexec(
        &mut self,
        desc: FileDescriptor,
        cloexec: bool,
    ) -> Result<i32, FileDescriptor> {
        self.allocate_fd_from_with_cloexec(desc, 0, cloexec)
    }

    /// Allocate from a Linux F_DUPFD lower bound with the same admitted table,
    /// files.max, rollback, and optional CLOEXEC transaction as ordinary open.
    pub fn allocate_fd_from_with_cloexec(
        &mut self,
        desc: FileDescriptor,
        min_fd: i32,
        cloexec: bool,
    ) -> Result<i32, FileDescriptor> {
        let limit = self.effective_fd_limit();
        self.files
            .lock()
            .allocate_fd_from_with_cloexec(desc, min_fd, cloexec, limit)
    }

    /// 获取指定 fd 对应的描述符引用
    ///
    /// GAP-5 slice 3: the returned `FdRef` holds the fd-table lock. Use it and
    /// drop it before calling any other fd method on this task (the lock is
    /// not reentrant); clone the descriptor (`try_clone_box`) to keep it.
    pub fn get_fd(&self, fd: i32) -> Option<FdRef<'_>> {
        let files = self.files.lock();
        if fd < 0 || files.fd_is_reserved(fd) || !files.fd_table.contains_key(&fd) {
            return None;
        }
        Some(FdRef { files, fd })
    }

    /// 移除并返回指定 fd 的描述符
    ///
    /// 关闭文件描述符时使用，描述符的 Drop 会自动处理资源清理
    /// R39-4 FIX: 同时清除 CLOEXEC 标记
    pub fn remove_fd(&mut self, fd: i32) -> Option<FileDescriptor> {
        self.files.lock().remove_fd(fd, &self.cap_table)
    }

    /// N4.2: True if any currently open FD in this process references the same
    /// `(wait_key, write_end)` open file description.
    pub fn has_fd_with_wait_key(
        &self,
        wait_key: crate::wait_key::WaitKey,
        write_end: bool,
    ) -> bool {
        let files = self.files.lock();
        let found = files.fd_table.iter().any(|(&fd, desc)| {
            if files.fd_is_reserved(fd) {
                return false;
            }
            let arm = desc.poll_arm();
            arm.wait_key() == Some(wait_key) && arm.is_write_end() == write_end
        });
        found
    }

    /// U.S3-B: decrement the CapEntry refcount carried by `desc` (if any) and
    /// revoke the capability at refcount→0 (last fd reference gone).
    ///
    /// This is THE single fd→cap teardown edge; every path that removes an fd
    /// from `fd_table` funnels here (`remove_fd`, `replace_fd_charged`
    /// displacement, `take_cloexec_fds_into` exec drain, and process-exit
    /// extraction in `free_process_resources`). Pairs with the explicit
    /// per-fd increments at the dup/F_DUPFD/CLONE_THREAD-install sites
    /// (U.S3-A3) and the allocate()-time refcount=1 (sys_socket/sys_accept).
    ///
    /// A failed decrement (InvalidCapId) is a NO-OP by design: a CLONE_THREAD
    /// sibling sharing this cap_table may have already driven the refcount to
    /// 0 and revoked (its last-close raced ours), or the cap was CLOFORK/
    /// CLOEXEC-revoked table-side while the fd lingered. The fd is then a
    /// documented dead-handle (ops fail EBADF-class) — never a double-revoke,
    /// because generation counters make revoke idempotent-safe.
    ///
    /// Lock context: called under the owning Process lock. CapTable's inner
    /// spinlock is a LEAF (without_interrupts + no callbacks), and revoke()
    /// only drops plain-data cap objects today (cap::Socket = ids;
    /// cap::Pipe/RegularFile = ids since U.S2-SLICE-3 — enforced by the
    /// CRITICAL-5 plain-data rule). CAUTION: if CapObject ever carries a Drop
    /// that re-locks (FileOps-like), the revoke must move outside the Process
    /// lock (R154-3/R169-4 class).
    pub(crate) fn decrement_fd_cap(&self, desc: &dyn FileOps) {
        decrement_fd_cap(&self.cap_table, desc)
    }

    /// R39-4 FIX: 设置或清除指定 fd 的 FD_CLOEXEC 标记
    pub fn set_fd_cloexec(&mut self, fd: i32, cloexec: bool) -> Result<(), ()> {
        self.files.lock().set_fd_cloexec(fd, cloexec)
    }

    /// Query whether `FD_CLOEXEC` is currently set on `fd`.
    pub fn is_fd_cloexec(&self, fd: i32) -> bool {
        self.files.lock().cloexec_fds.contains(&fd)
    }

    /// `close_range(2)` `CLOSE_RANGE_UNSHARE`: if this task shares its `FilesTable`
    /// with siblings (`owners > 1`), clone all open non-reserved descriptors
    /// outside `exclude_range` into a fresh private `FilesTable`, charge the
    /// cgroup FD budget, bump capability refcounts, and return the previous
    /// `close_range(2)` `CLOSE_RANGE_UNSHARE`: if `self.files` is currently shared
    /// with siblings (`owners > 1`), clone all open non-reserved descriptors
    /// outside `exclude_range` into a fresh private `FilesTable`.
    ///
    /// Returns `Ok(Some(old_arc))` so the caller drops `old_arc` outside `Process`
    /// lock, or `Err((err, rollback_fds, extra_drop))` so any partially cloned
    /// descriptors also drop strictly outside `Process` lock (preserving R154-3 / R155-3).
    pub fn unshare_files_excluding(
        &mut self,
        exclude_range: Option<(i32, i32)>,
    ) -> Result<
        Option<Arc<FilesTable>>,
        (
            SyscallError,
            AdmittedVec<(i32, FileDescriptor)>,
            Option<FileDescriptor>,
        ),
    > {
        let empty_rollback = || AdmittedVec::new(HeapClass::CoreProcess);
        if self.files.lock().owners <= 1 {
            return Ok(None);
        }
        let new_table = Arc::try_new(FilesTable::new())
            .map_err(|_| (SyscallError::ENOMEM, empty_rollback(), None))?;
        let charge_cgroup = self.cgroup_id;
        let cloned_count: u64;
        {
            let mut old_state = self.files.lock();
            if old_state.owners <= 1 {
                return Ok(None);
            }

            let keep_fd = |fd: i32| -> bool {
                !old_state.fd_is_reserved(fd)
                    && !exclude_range.is_some_and(|(lo, hi)| fd >= lo && fd <= hi)
            };
            let fd_count = old_state.fd_table.keys().filter(|&&fd| keep_fd(fd)).count();
            let cloexec_count = old_state
                .cloexec_fds
                .iter()
                .filter(|&fd| keep_fd(fd))
                .count();

            let mut cloned_fds: AdmittedVec<(i32, FileDescriptor)> =
                AdmittedVec::new(HeapClass::CoreProcess);
            if cloned_fds.try_reserve_exact(fd_count).is_err() {
                return Err((SyscallError::ENOMEM, empty_rollback(), None));
            }
            let mut clone_failed = false;
            let mut extra_drop: Option<FileDescriptor> = None;
            for (&fd, desc) in old_state.fd_table.iter() {
                if !keep_fd(fd) {
                    continue;
                }
                match desc.try_clone_box() {
                    Ok(cloned) => {
                        if let Err((_, (_, failed_desc))) = cloned_fds.try_push((fd, cloned)) {
                            extra_drop = Some(failed_desc);
                            clone_failed = true;
                            break;
                        }
                    }
                    Err(()) => {
                        clone_failed = true;
                        break;
                    }
                }
            }
            if clone_failed {
                drop(old_state);
                return Err((SyscallError::ENOMEM, cloned_fds, extra_drop));
            }

            let mut new_state = new_table.lock();
            new_state.charge_cgroup = charge_cgroup;
            if new_state.fd_table.ensure_capacity_for(fd_count).is_err()
                || new_state
                    .cloexec_fds
                    .ensure_capacity_for(cloexec_count)
                    .is_err()
            {
                drop(new_state);
                drop(old_state);
                return Err((SyscallError::ENOMEM, cloned_fds, None));
            }

            cloned_count = cloned_fds.len() as u64;
            if cloned_count > 0
                && crate::cgroup::try_charge_fds(charge_cgroup, cloned_count).is_err()
            {
                drop(new_state);
                drop(old_state);
                return Err((SyscallError::EMFILE, cloned_fds, None));
            }

            let mut bumped_caps: AdmittedVec<cap::CapId> = AdmittedVec::new(HeapClass::CoreProcess);
            if bumped_caps.try_reserve_exact(cloned_fds.len()).is_err() {
                if cloned_count > 0 {
                    crate::cgroup::uncharge_fds(charge_cgroup, cloned_count);
                }
                drop(new_state);
                drop(old_state);
                return Err((SyscallError::ENOMEM, cloned_fds, None));
            }
            let mut cap_bump_failed = false;
            for (_, desc) in cloned_fds.iter() {
                if let Some(cap_id) = desc.cap_id() {
                    if self.cap_table.increment_refcount(cap_id).is_err() {
                        cap_bump_failed = true;
                        break;
                    }
                    if bumped_caps.try_push(cap_id).is_err() {
                        let _ = self.cap_table.decrement_refcount(cap_id);
                        cap_bump_failed = true;
                        break;
                    }
                }
            }
            if cap_bump_failed {
                for &cap_id in bumped_caps.iter() {
                    let _ = self.cap_table.decrement_refcount(cap_id);
                }
                if cloned_count > 0 {
                    crate::cgroup::uncharge_fds(charge_cgroup, cloned_count);
                }
                drop(new_state);
                drop(old_state);
                return Err((SyscallError::EMFILE, cloned_fds, None));
            }
            while let Some((fd, desc)) = cloned_fds.pop() {
                let _ = new_state.fd_table.insert_unique_reserved(fd, desc);
            }
            for fd in old_state.cloexec_fds.iter() {
                if keep_fd(fd) {
                    let _ = new_state.cloexec_fds.insert_reserved(fd);
                }
            }
            new_state.fds_charged_count = cloned_count;
            let _was_last = old_state.release_owner();
            debug_assert!(!_was_last, "unshare_files_excluding checked owners > 1");
        }

        let old_arc = core::mem::replace(&mut self.files, new_table);
        Ok(Some(old_arc))
    }

    /// `close_range(2)` `CLOSE_RANGE_CLOEXEC`: mark every open non-reserved FD
    /// in `[lo, hi]` with `FD_CLOEXEC`, pre-reserving capacity atomically before
    /// mutating the set.
    pub fn set_fd_cloexec_range(&mut self, lo: i32, hi: i32) -> Result<(), SyscallError> {
        let mut files = self.files.lock();
        let mut to_add = 0usize;
        for &fd in files.fd_table.keys() {
            if fd >= lo && fd <= hi && !files.fd_is_reserved(fd) && !files.cloexec_fds.contains(&fd)
            {
                to_add += 1;
            }
        }
        if to_add == 0 {
            return Ok(());
        }
        let additional = files
            .pending_cloexec_reservations()
            .checked_add(to_add)
            .ok_or(SyscallError::ENOMEM)?;
        files
            .cloexec_fds
            .ensure_capacity_for(additional)
            .map_err(|_| SyscallError::ENOMEM)?;
        let mut batch = [0i32; 32];
        loop {
            let mut n = 0usize;
            for &fd in files.fd_table.keys() {
                if fd >= lo
                    && fd <= hi
                    && !files.fd_is_reserved(fd)
                    && !files.cloexec_fds.contains(&fd)
                {
                    batch[n] = fd;
                    n += 1;
                    if n == batch.len() {
                        break;
                    }
                }
            }
            if n == 0 {
                break;
            }
            for &fd in &batch[..n] {
                let _ = files.cloexec_fds.insert_reserved(fd);
            }
        }
        Ok(())
    }

    /// `close_range(2)` zero-heap batch removal: extracts up to `out.len()` open
    /// non-reserved descriptors in `[lo, hi]` with their optional epoll detach
    /// metadata so the caller detaches watches and drops descriptors outside
    /// `Process` lock (preserving R155-3 / R169-4).
    ///
    /// Returns `(written, highest_examined_fd)` so callers advance their scan
    /// cursor monotonically and always terminate even if a `CLONE_FILES` sibling
    /// opens new descriptors concurrently.
    pub fn take_fds_in_range_batch(
        &mut self,
        lo: i32,
        hi: i32,
        out: &mut [Option<(FileDescriptor, Option<(crate::wait_key::WaitKey, bool)>)>],
        epoll_active: bool,
    ) -> (usize, Option<i32>) {
        let mut fds = [0i32; 32];
        let cap = out.len().min(fds.len());
        let n = {
            let files = self.files.lock();
            let mut count = 0usize;
            for &fd in files.fd_table.keys() {
                if fd >= lo && fd <= hi && !files.fd_is_reserved(fd) {
                    fds[count] = fd;
                    count += 1;
                    if count == cap {
                        break;
                    }
                }
            }
            count
        };
        let highest_examined = (n > 0).then(|| fds[n - 1]);
        let mut written = 0usize;
        for &fd in &fds[..n] {
            if let Some(desc) = self.remove_fd(fd) {
                let detach = if epoll_active {
                    let arm = desc.poll_arm();
                    arm.wait_key().and_then(|wk| {
                        let write_end = arm.is_write_end();
                        (!self.has_fd_with_wait_key(wk, write_end)).then_some((wk, write_end))
                    })
                } else {
                    None
                };
                out[written] = Some((desc, detach));
                written += 1;
            }
        }
        (written, highest_examined)
    }

    /// R39-4 / R169-4: drain the close-on-exec descriptors into the caller's
    /// pre-reserved buffer under the fd-table lock; the caller uncharges and
    /// drops them after releasing every lock. See `FdState::take_cloexec_fds_into`.
    #[must_use = "the returned closed count must be uncharged from the per-cgroup \
                  FD budget (L5) OUTSIDE the Process lock (R169-4)"]
    pub fn take_cloexec_fds_into(&mut self, removed: &mut Vec<FileDescriptor>) -> u64 {
        self.files
            .lock()
            .take_cloexec_fds_into(removed, &self.cap_table)
    }

    /// J2-7: Install `desc` at a caller-chosen `fd` (dup2/dup3 semantics),
    /// replacing any existing entry, with NET-AWARE, FAIL-CLOSED per-cgroup FD
    /// accounting:
    /// - Empty slot → net +1: charge the budget BEFORE mutating; on over-budget
    ///   return `Err(())` (caller surfaces EMFILE) leaving the table UNCHANGED.
    /// - Occupied slot → net 0: the replaced entry's existing charge is reused,
    ///   so no charge/uncharge occurs and the operation can never fail on budget.
    ///
    /// Returns the displaced `FileDescriptor` (if any) so the caller can drop it
    /// OUTSIDE the Process lock (R155-3: socket destructors re-lock other PCBs).
    /// CLOEXEC on the target fd is cleared (the dup copy is not close-on-exec
    /// unless dup3's O_CLOEXEC sets it afterwards).
    pub fn replace_fd_charged(
        &mut self,
        fd: i32,
        desc: FileDescriptor,
    ) -> Result<Option<FileDescriptor>, FileDescriptor> {
        self.replace_fd_charged_with_cloexec(fd, desc, false)
    }

    /// Net-aware dup2/dup3 publication with optional atomic CLOEXEC marking.
    /// Every allocation is prepared before the old descriptor is displaced.
    pub fn replace_fd_charged_with_cloexec(
        &mut self,
        fd: i32,
        desc: FileDescriptor,
        cloexec: bool,
    ) -> Result<Option<FileDescriptor>, FileDescriptor> {
        let limit = self.effective_fd_limit();
        self.files
            .lock()
            .replace_fd_charged_with_cloexec(fd, desc, cloexec, limit, &self.cap_table)
    }

    /// Exclusive numeric bound for new descriptors. Existing/inherited entries
    /// above a lowered soft limit remain usable; reserved commit is infallible.
    pub fn effective_fd_limit(&self) -> i32 {
        self.rlimits[RLIMIT_NOFILE].rlim_cur.min(MAX_FD as u64) as i32
    }

    fn next_available_fd_from(&self, min_fd: i32) -> Option<i32> {
        let limit = self.effective_fd_limit();
        self.files.lock().next_available_fd_from(min_fd, limit)
    }

    /// 重置时间片
    ///
    /// F.2: Now factors in cgroup cpu_weight for resource governance.
    pub fn reset_time_slice(&mut self) {
        self.time_slice = calculate_time_slice_with_cgroup(self.dynamic_priority, self.cgroup_id);
    }

    // ========================================================================
    // E.4 Priority Inheritance (PI) Methods
    // ========================================================================

    /// E.4 PI: 重新计算包含 PI 的有效优先级
    ///
    /// `dynamic_priority` = min(base_dynamic_priority, min(all pi_boosts))
    /// Returns true if the effective priority changed.
    ///
    /// F.2: Now factors in cgroup cpu_weight when recalculating time slice.
    pub fn recompute_effective_priority(&mut self) -> bool {
        let inherited = self.pi_boosts.values().min().copied();
        let base = self.base_dynamic_priority;
        let effective = inherited.map_or(base, |p| core::cmp::min(p, base));
        if effective != self.dynamic_priority {
            self.dynamic_priority = effective;
            self.time_slice =
                calculate_time_slice_with_cgroup(self.dynamic_priority, self.cgroup_id);
            true
        } else {
            false
        }
    }

    /// E.4 PI: Get the current effective priority (read-only accessor).
    ///
    /// Returns the current `dynamic_priority`, which is the effective priority
    /// after considering both base priority and any active PI boosts.
    /// This is the priority used by the scheduler for task selection.
    pub fn effective_priority(&self) -> Priority {
        self.dynamic_priority
    }

    /// RF178-8: reserve the allocation needed if this waiter later inherits
    /// `key` during robust-owner exit or normal PI unlock.
    ///
    /// The caller holds this PCB lock across the reservation publication. Every
    /// unrelated boost insertion preserves one additional spare while this key
    /// is reserved, so the capacity cannot be stolen before handoff.
    pub fn try_reserve_pi_boost(&mut self, key: FutexKey) -> Result<(), ()> {
        match self.pi_boost_reservation {
            Some(existing) if existing == key => return Ok(()),
            Some(_) => return Err(()),
            None => {}
        }
        if self.pi_boosts.contains_key(&key) {
            return Ok(());
        }
        self.pi_boosts.try_reserve(1).map_err(|_| ())?;
        self.pi_boost_reservation = Some(key);
        Ok(())
    }

    /// RF178-8: release an unused handoff reservation. Capacity is retained;
    /// this operation never allocates or deallocates.
    pub fn cancel_pi_boost_reservation(&mut self, key: &FutexKey) {
        if self.pi_boost_reservation.as_ref() == Some(key) {
            self.pi_boost_reservation = None;
        }
    }

    /// RF178-8: set or clear one keyed PI donation with fallible growth.
    ///
    /// Replacements/removals are allocation-free. A new key either consumes
    /// its pre-reserved handoff slot or reserves enough room for the insertion
    /// *and* any other outstanding handoff reservation before mutation.
    pub fn try_update_pi_boost(
        &mut self,
        key: FutexKey,
        donated: Option<Priority>,
    ) -> Result<bool, ()> {
        match donated {
            Some(priority) => {
                if let Some(existing) = self.pi_boosts.get_mut(&key) {
                    if *existing == priority {
                        return Ok(false);
                    }
                    *existing = priority;
                    return Ok(self.recompute_effective_priority());
                }

                let consumes_reservation = self.pi_boost_reservation == Some(key);
                if !consumes_reservation {
                    // Preserve a different waiter's reserved slot. All boost
                    // insertions pass through this method, so it cannot be stolen.
                    let additional = 1 + usize::from(self.pi_boost_reservation.is_some());
                    self.pi_boosts.try_reserve(additional).map_err(|_| ())?;
                }
                self.pi_boosts.try_insert(key, priority).map_err(|_| ())?;
                if consumes_reservation {
                    self.pi_boost_reservation = None;
                }
                Ok(self.recompute_effective_priority())
            }
            None => {
                self.cancel_pi_boost_reservation(&key);
                if self.pi_boosts.remove(&key).is_some() {
                    Ok(self.recompute_effective_priority())
                } else {
                    Ok(false)
                }
            }
        }
    }

    /// E.4 PI: 记录 / 清除当前等待的 futex（用于链式 PI）
    pub fn set_waiting_on_futex(&mut self, key: Option<FutexKey>) {
        self.waiting_on_futex = key;
    }

    /// E.4 PI: 获取当前等待的 futex key（用于链式 PI）
    pub fn get_waiting_on_futex(&self) -> Option<FutexKey> {
        self.waiting_on_futex
    }

    // ========================================================================
    // Standard Priority Methods (updated for PI awareness)
    // ========================================================================

    /// 更新动态优先级（用于公平调度）
    ///
    /// E.4 PI: Now operates on base_dynamic_priority and recomputes effective.
    pub fn update_dynamic_priority(&mut self) {
        // 简单的优先级提升策略
        if self.base_dynamic_priority > 0 {
            self.base_dynamic_priority -= 1;
            self.recompute_effective_priority();
        }
    }

    /// 降低动态优先级（惩罚CPU密集型进程）
    ///
    /// E.4 PI: Now operates on base_dynamic_priority and recomputes effective.
    pub fn decrease_dynamic_priority(&mut self) {
        if self.base_dynamic_priority < 139 {
            self.base_dynamic_priority += 1;
            self.recompute_effective_priority();
        }
    }

    /// R65-19 FIX: 饥饿防止 - 提升长时间等待进程的优先级
    ///
    /// 每次调度器tick时，对所有就绪但未运行的进程增加wait_ticks。
    /// 当wait_ticks超过阈值(STARVATION_THRESHOLD)时，提升动态优先级。
    ///
    /// # 算法
    ///
    /// - 每STARVATION_THRESHOLD个tick提升1级优先级
    /// - 最多提升到静态优先级（不会超过原始优先级）
    /// - 提升后重置wait_ticks，开始新的等待周期
    ///
    /// # 防饥饿保证
    ///
    /// 即使低优先级进程被高优先级进程持续抢占，经过足够长的等待时间后，
    /// 其优先级会被逐渐提升直到获得运行机会。
    ///
    /// # R66-4 FIX: Priority Boost Cap
    ///
    /// Previously, dynamic_priority could be boosted below static priority,
    /// allowing low-priority processes to gain higher priority than intended.
    /// Now capped at static priority to prevent priority inversion abuse.
    ///
    /// # E.4 PI: Updated for priority inheritance
    ///
    /// Now operates on base_dynamic_priority and recomputes effective priority.
    pub fn check_and_boost_starved(&mut self) {
        // RF178-33 FIX: A sparse bounded scheduler scan can observe several
        // starvation periods at once. Fold the quotient into every available
        // boost and retain the exact sub-threshold remainder. Complete periods
        // are consumed even at the static-priority floor, matching the original
        // one-period reset policy without scan-frequency dependence.
        let periods = self.wait_ticks / STARVATION_THRESHOLD;
        if periods == 0 {
            return;
        }
        let available = self.base_dynamic_priority.saturating_sub(self.priority) as u64;
        let boosts = periods.min(available);
        if boosts != 0 {
            self.base_dynamic_priority = self
                .base_dynamic_priority
                .saturating_sub(boosts.min(u8::MAX as u64) as u8);
            self.recompute_effective_priority();
        }
        self.wait_ticks %= STARVATION_THRESHOLD;
    }

    /// RF178-33 FIX: Start a fresh Ready residence epoch.
    ///
    /// A Ready-to-Ready queue move preserves credit. `stopped` and `on_cpu`
    /// are part of runnable readiness, so resuming a Ready-but-stopped task or
    /// preempting a Ready-marked on-CPU task starts a new epoch as well.
    ///
    /// C3 (#90): every wake ends here, so this is where a task that is off its
    /// CPU is published to the work-stealing hint: the state is written, and
    /// the caller still holds this PCB's lock. A task that is still on a CPU
    /// cannot be stolen; it is published when it releases the CPU.
    ///
    /// C3 repair 3: a task that is on its CPU, typically a waiter halted there
    /// as the current task, is still published to `wait_kick`, so that its
    /// CPU does not halt through the wake and is kicked if it already has.
    #[inline]
    pub fn enter_ready_at(&mut self, now_tick: u64) {
        let on_cpu = self.on_cpu.load(Ordering::Acquire);
        let starts_new_epoch = self.state != ProcessState::Ready || self.stopped || on_cpu;
        self.state = ProcessState::Ready;
        if starts_new_epoch {
            self.wait_ticks = 0;
            self.wait_age_tick = now_tick;
        }
        if !on_cpu {
            note_publication(self.pid);
        } else {
            crate::wait_kick::note_ready(self.pid);
        }
    }

    /// RF178-33 FIX: Publish newly-created or explicitly re-enqueued work.
    /// Constructor/fork preparation time is not scheduler queue residence.
    #[inline]
    pub fn publish_ready_at(&mut self, now_tick: u64) {
        self.state = ProcessState::Ready;
        self.procfs_unpublished = false;
        self.wait_ticks = 0;
        self.wait_age_tick = now_tick;
        note_publication(self.pid);
    }

    /// RF178-33 FIX: Mark a task Running and stop Ready-wait accounting.
    #[inline]
    pub fn enter_running_at(&mut self, now_tick: u64) {
        self.state = ProcessState::Running;
        self.wait_ticks = 0;
        self.wait_age_tick = now_tick;
    }

    /// RF178-33 FIX: Mark a task blocked and exclude the blocked interval.
    #[inline]
    pub fn enter_blocked_at(&mut self, now_tick: u64) {
        self.state = ProcessState::Blocked;
        self.wait_ticks = 0;
        self.wait_age_tick = now_tick;
    }

    /// RF178-33 FIX: Mark a task stopped and exclude the stopped interval.
    #[inline]
    pub fn enter_stopped_at(&mut self, now_tick: u64) {
        self.state = ProcessState::Stopped;
        self.stopped = true;
        self.wait_ticks = 0;
        self.wait_age_tick = now_tick;
    }

    /// True when the scheduler must exclude this task as stopped.
    ///
    /// A task parked in a job-control stop (`self.stopped == true`) is briefly
    /// allowed to run its kernel `wait_for_job_control_resume` loop when a
    /// debugger posts `PTRACE_ATTACH` or `PTRACE_INTERRUPT` (`ptrace_request_stop_sig != 0`),
    /// so it can capture its frame, set `ptrace_stopped = true`, and notify the
    /// tracer while keeping `self.stopped` intact until `SIGCONT`.
    #[inline]
    pub fn is_sched_stopped(&self) -> bool {
        if self.pending_kill.load(Ordering::Acquire) {
            return false;
        }
        if self.ptrace_stopped {
            return true;
        }
        self.stopped && self.ptrace_request_stop_sig == 0
    }

    /// R65-19 FIX: 重置等待时间（进程被调度运行时调用）
    #[inline]
    pub fn reset_wait_ticks(&mut self) {
        self.wait_ticks = 0;
        self.wait_age_tick = crate::get_ticks();
    }

    /// Wave 3: Inherit POSIX/Linux scheduling policy, nice value, RT/deadline
    /// parameters, and honor `SCHED_RESET_ON_FORK` for child processes/threads.
    pub fn inherit_sched_from(&mut self, parent: &Process) {
        self.sched_reset_on_fork = false;
        self.sched_util_min = parent.sched_util_min;
        self.sched_util_max = parent.sched_util_max;
        if parent.sched_reset_on_fork {
            // P1-6 FIX: Linux SCHED_RESET_ON_FORK only resets RT/deadline policies
            // (SCHED_FIFO=1, SCHED_RR=2, SCHED_DEADLINE=6) to SCHED_OTHER=0; it
            // preserves SCHED_BATCH(3) and SCHED_IDLE(5) so an unprivileged
            // SCHED_IDLE task cannot escalate to SCHED_OTHER via fork().
            self.sched_policy = if matches!(parent.sched_policy, 1 | 2 | 6) {
                0 // SCHED_OTHER
            } else {
                parent.sched_policy
            };
            self.sched_rt_priority = 0;
            self.sched_runtime = 0;
            self.sched_deadline = 0;
            self.sched_period = 0;
            self.nice = parent.nice.max(0);
            let prio = if self.sched_policy == 5 {
                139
            } else {
                (120 + self.nice).clamp(100, 139) as Priority
            };
            self.priority = prio;
            self.base_dynamic_priority = prio;
            self.dynamic_priority = prio;
        } else {
            self.sched_policy = parent.sched_policy;
            self.sched_rt_priority = parent.sched_rt_priority;
            self.sched_runtime = parent.sched_runtime;
            self.sched_deadline = parent.sched_deadline;
            self.sched_period = parent.sched_period;
            self.nice = parent.nice;
            self.priority = parent.priority;
            self.base_dynamic_priority = parent.base_dynamic_priority;
            self.dynamic_priority = parent.base_dynamic_priority;
        }
    }

    /// R65-19 FIX: 增加等待时间（调度器tick时调用）
    #[inline]
    pub fn age_wait_ticks_to(&mut self, now_tick: u64) {
        // RF178-33 FIX: Only genuine off-CPU Ready residence earns aging
        // credit. Lifecycle edges re-anchor wait_age_tick, so returning here
        // cannot cause Running, Blocked, or Stopped time to be folded later.
        if self.state != ProcessState::Ready || self.stopped || self.on_cpu.load(Ordering::Acquire)
        {
            return;
        }
        let elapsed = now_tick.saturating_sub(self.wait_age_tick);
        self.wait_ticks = self.wait_ticks.saturating_add(elapsed);
        self.wait_age_tick = now_tick;
    }

    /// 恢复静态优先级
    ///
    /// E.4 PI: Now resets base_dynamic_priority and recomputes effective priority.
    pub fn restore_static_priority(&mut self) {
        self.base_dynamic_priority = self.priority;
        self.recompute_effective_priority();
    }

    /// U.S2-3B FIX: Read current credential generation counter for LSM TOCTOU
    /// defense. Incremented on every credential mutation (setuid/setgid/setgroups).
    #[inline]
    pub fn cred_generation(&self) -> u64 {
        self.credentials.generation()
    }

    /// Try to read credentials without exposing a writable credential lock to
    /// callers or yielding while the caller holds this PCB lock.
    ///
    /// R186 review-fix: mutation is intentionally confined to this module's
    /// generation-publishing transaction, so no caller can change credentials
    /// while bypassing the shared generation counter.
    #[inline]
    pub fn try_credentials_read(&self) -> Option<CredentialReadGuard<'_>> {
        self.credentials.try_read()
    }

    /// Clone the shared credential identity for a transaction that must keep a
    /// read guard alive independently of a mutable `Process` borrow.
    #[inline]
    pub fn shared_credentials(&self) -> Arc<SharedCredentials> {
        Arc::clone(&self.credentials)
    }

    /// Bind an owned authorization token to this exact PCB credential identity.
    #[inline]
    pub fn credentials_match_authorization(&self, authorization: &CredentialAuthorization) -> bool {
        authorization.matches(&self.credentials)
    }

    /// Install the exact credential identity selected by clone/fork preparation
    /// before the child is schedulable.
    #[inline]
    pub(crate) fn install_shared_credentials_for_clone(
        &mut self,
        credentials: Arc<SharedCredentials>,
    ) {
        assert_eq!(
            self.state,
            ProcessState::Provisioning,
            "credential identity may only be installed on a provisioning child"
        );
        assert_eq!(
            self.credentials.generation(),
            0,
            "provisioning child credential identity was already mutated"
        );
        self.credentials = credentials;
    }

    /// Install a freshly cloned `Credentials` value in place on a provisioning
    /// `fork()` child whose `SharedCredentials` wrapper is exclusively owned,
    /// avoiding a redundant `Arc<SharedCredentials>` allocation and drop.
    #[inline]
    pub(crate) fn install_credentials_for_fork(&mut self, credentials: Credentials) {
        assert_eq!(
            self.state,
            ProcessState::Provisioning,
            "fork credentials may only be installed on a provisioning child"
        );
        assert_eq!(
            Arc::strong_count(&self.credentials),
            1,
            "fork child must exclusively own its SharedCredentials wrapper"
        );
        self.credentials.replace_unpublished(credentials);
    }

    /// Read-only capability-table observability for boot diagnostics.
    #[inline]
    pub fn capability_count(&self) -> usize {
        self.cap_table.len()
    }

    /// Opaque cloneable authority for this exact capability table. Cross-crate
    /// brokers may carry it, but cannot dereference it or invoke raw mint APIs.
    pub fn capability_table_authority(&self) -> CapabilityTableAuthority {
        CapabilityTableAuthority {
            table: Arc::clone(&self.cap_table),
        }
    }

    /// Identity-bound, LSM-mediated two-phase mint broker. Raw production-table
    /// access never leaves this module; callers receive only an opaque prepared
    /// grant whose authorization token remains live through publication/audit.
    pub fn prepare_capability_allocation_authorized<'a>(
        &self,
        authority: &'a CapabilityTableAuthority,
        authorization: CredentialAuthorization,
    ) -> Result<crate::syscall::AuthorizedCapReservation<'a>, SyscallError> {
        if !self.credentials_match_authorization(&authorization)
            || !Arc::ptr_eq(&self.cap_table, &authority.table)
        {
            return Err(SyscallError::EPERM);
        }
        let credentials = authorization.read();
        let proc_ctx = LsmProcessCtx::new(
            self.pid,
            self.tgid,
            credentials.uid,
            credentials.gid,
            credentials.euid,
            credentials.egid,
        );
        lsm::hook_task_cap_modify(&proc_ctx, cap::CapId::INVALID, lsm::cap_op::ALLOCATE)
            .map_err(|_| SyscallError::EPERM)?;
        let capability = authority
            .table
            .prepare_allocation()
            .map_err(crate::syscall::cap_error_to_syscall)?;
        drop(credentials);
        Ok(crate::syscall::AuthorizedCapReservation::new(
            capability,
            proc_ctx,
            authorization,
        ))
    }

    /// Single-lock identity-bound, LSM-mediated capability allocation + install
    /// for callers whose `CapEntry` is already built and whose remaining
    /// publication steps (e.g., `set_cap_id` + `commit_reserved_fd`) are
    /// infallible. Halves `cap_table` `without_interrupts` + lock acquisitions
    /// while preserving exact LSM and `R35-AUDIT-1` audit invariants.
    pub fn allocate_capability_authorized_direct(
        &self,
        authority: &CapabilityTableAuthority,
        authorization: CredentialAuthorization,
        entry: cap::CapEntry,
    ) -> Result<(cap::CapId, crate::syscall::AuthorizedCapGrant), SyscallError> {
        if !Arc::ptr_eq(&self.cap_table, &authority.table) {
            return Err(SyscallError::EPERM);
        }
        self.allocate_capability_authorized_in_place(authorization, entry)
    }

    /// Zero-clone sibling of [`Self::allocate_capability_authorized_direct`]
    /// for callers already holding the locked `&Process` directly (avoids
    /// cloning and dropping `Arc<CapTable>` via `capability_table_authority()`).
    pub fn allocate_capability_authorized_in_place(
        &self,
        authorization: CredentialAuthorization,
        entry: cap::CapEntry,
    ) -> Result<(cap::CapId, crate::syscall::AuthorizedCapGrant), SyscallError> {
        if !self.credentials_match_authorization(&authorization) {
            return Err(SyscallError::EPERM);
        }
        let credentials = authorization.read();
        let proc_ctx = LsmProcessCtx::new(
            self.pid,
            self.tgid,
            credentials.uid,
            credentials.gid,
            credentials.euid,
            credentials.egid,
        );
        if !lsm::is_permissive_noop() {
            lsm::hook_task_cap_modify(&proc_ctx, cap::CapId::INVALID, lsm::cap_op::ALLOCATE)
                .map_err(|_| SyscallError::EPERM)?;
        }
        let cap_id = self
            .cap_table
            .allocate(entry)
            .map_err(crate::syscall::cap_error_to_syscall)?;
        drop(credentials);
        Ok((
            cap_id,
            crate::syscall::AuthorizedCapGrant::new(cap_id, proc_ctx, authorization),
        ))
    }

    #[inline]
    pub(crate) fn capability_table_is_shared(&self) -> bool {
        Arc::strong_count(&self.cap_table) > 1
    }

    pub(crate) fn try_clone_capability_table_for_fork(
        &self,
        reconciled_refcounts: Option<&[(cap::CapId, usize)]>,
    ) -> Result<CapabilityTableInheritance, ()> {
        let mut table = self.cap_table.try_clone_for_fork()?;
        if let Some(refcounts) = reconciled_refcounts {
            table.reconcile_refcounts_after_fork(refcounts);
        }
        let table = Arc::try_new(table).map_err(|_| ())?;
        Ok(CapabilityTableInheritance { table })
    }

    /// Populate an unpublished child's already-allocated empty `CapTable`
    /// directly during `fork()`, avoiding allocating and immediately dropping
    /// a second `Arc<CapTable>`.
    pub(crate) fn try_populate_capability_table_for_fork(
        &self,
        child: &Process,
        reconciled_refcounts: Option<&[(cap::CapId, usize)]>,
    ) -> Result<(), ()> {
        debug_assert_eq!(Arc::strong_count(&child.cap_table), 1);
        self.cap_table
            .try_clone_into_empty_for_fork(&child.cap_table, reconciled_refcounts)
    }

    #[inline]
    pub(crate) fn share_capability_table(&self) -> CapabilityTableInheritance {
        CapabilityTableInheritance {
            table: Arc::clone(&self.cap_table),
        }
    }

    #[inline]
    pub(crate) fn install_capability_table(&mut self, inheritance: CapabilityTableInheritance) {
        self.cap_table = inheritance.table;
    }

    #[inline]
    pub(crate) fn capability_increment_refcount(&self, cap_id: cap::CapId) {
        let _ = self.cap_table.increment_refcount(cap_id);
    }

    #[inline]
    pub fn capability_lookup(&self, cap_id: cap::CapId) -> Result<cap::CapEntry, cap::CapError> {
        self.cap_table.lookup(cap_id)
    }

    #[inline]
    pub fn capability_with_entry<R, F>(&self, cap_id: cap::CapId, f: F) -> Result<R, cap::CapError>
    where
        F: FnOnce(&cap::CapEntry) -> R,
    {
        self.cap_table.with_entry(cap_id, f)
    }

    #[inline]
    /// GAP-5 (review D4): return the payload-charge share of an object this task
    /// allocated and then gave up for its creator's shared one (`drop_displaced`).
    pub(crate) fn release_displaced_charge(&mut self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        if let Some(charge) = self._heap_charge.as_mut() {
            charge
                .release_after_deallocation(bytes)
                .expect("GAP-5: displaced object charge exceeds the PCB payload");
        }
    }

    /// GAP-5 G7: the pending set this task can act on: its own (thread-directed)
    /// signals plus its group's process-directed ones.
    pub fn pending_bits(&self) -> u64 {
        self.pending_signals.bits() | self.thread_group.shared_pending()
    }

    /// GAP-5 G7: make sure this task holds `signal` in its own set before acting
    /// on it. A signal only in the group set is moved here atomically, so of
    /// several members that selected it exactly one gets it. Returns false when
    /// another member already took it.
    pub(crate) fn claim_pending(&mut self, signal: crate::signal::Signal) -> bool {
        if self.pending_signals.is_pending(signal) {
            return true;
        }
        if let Some(info) = self.thread_group.claim_shared_with_info(signal) {
            if let Some(si) = info {
                let _ = self.rt_sigqueue.push(si);
            }
            self.pending_signals.set(signal);
            self.group_claimed |= signal.bit();
            return true;
        }
        false
    }

    /// N2.6a: IRQ-safe non-blocking variant of [`claim_pending`].
    pub(crate) fn try_claim_pending_irq(&mut self, signal: crate::signal::Signal) -> bool {
        if self.pending_signals.is_pending(signal) {
            return true;
        }
        if let Some(info) = self.thread_group.try_claim_shared_with_info_irq(signal) {
            if let Some(si) = info {
                let _ = self.rt_sigqueue.push_no_alloc(si);
            }
            self.pending_signals.set(signal);
            self.group_claimed |= signal.bit();
            return true;
        }
        false
    }

    /// N2.6a: peek the oldest queued `SigInfo` for `signal` in this task's own
    /// queue (synthesizing default `SI_USER` metadata if none was queued).
    pub(crate) fn peek_own_siginfo(&self, signal: crate::signal::Signal) -> crate::signal::SigInfo {
        self.rt_sigqueue
            .peek(signal)
            .unwrap_or_else(|| crate::signal::SigInfo::default_for(signal))
    }

    /// GAP-5 G7: drop `signal` from this task's own set and its group's set.
    pub(crate) fn discard_pending(&mut self, signal: crate::signal::Signal) {
        self.rt_sigqueue.remove_all(signal);
        self.pending_signals.clear(signal);
        self.group_claimed &= !signal.bit();
        self.thread_group.discard_shared_signal(signal);
    }

    /// GAP-5 G7: the pending set that interrupts this task's waits: its own
    /// signals, plus the group signals it is the member chosen for.
    pub fn wait_pending_bits(&self) -> u64 {
        self.pending_signals.bits() | (self.thread_group.shared_pending() & self.shared_chosen)
    }

    /// GAP-5 G7 + N2.6a: this task delivered or consumed ONE instance of `signal`.
    /// Returns its `SigInfo`. If additional queued instances of `signal` remain
    /// in `rt_sigqueue` (RT signals 32..=64), keeps the pending bit set for the
    /// next delivery in FIFO order.
    pub(crate) fn consume_own_pending(
        &mut self,
        signal: crate::signal::Signal,
    ) -> crate::signal::SigInfo {
        let info = self
            .rt_sigqueue
            .pop(signal)
            .unwrap_or_else(|| crate::signal::SigInfo::default_for(signal));
        if !self.rt_sigqueue.has_signal(signal) {
            self.pending_signals.clear(signal);
            self.group_claimed &= !signal.bit();
        }
        // If a blocked debugger-injected signal was retained in `ptrace_injected_sig`
        // or `ptrace_deferred_sig` because `rt_sigqueue` was previously full,
        // opportunistically migrate it now.
        if let Some(retained_sig) = self.ptrace_injected_sig {
            if (self.blocked & !crate::signal::uncatchable_mask()) & retained_sig.bit() != 0 {
                let retained_si = self
                    .ptrace_injected_siginfo
                    .unwrap_or_else(|| crate::signal::SigInfo::default_for(retained_sig));
                if self.requeue_ptrace_blocked_signal(retained_sig, retained_si) {
                    self.ptrace_injected_sig = None;
                    self.ptrace_injected_siginfo = None;
                }
            }
        }
        self.drain_ptrace_deferred_signal();
        info
    }

    /// Pending signal bitmask for signals retained in ptrace overflow slots
    /// (`ptrace_injected_sig` and `ptrace_deferred_sig`).
    #[inline]
    pub(crate) fn ptrace_pending_bits(&self) -> u64 {
        self.ptrace_injected_sig.map_or(0, |s| s.bit())
            | self.ptrace_deferred_sig.map_or(0, |(s, _)| s.bit())
    }

    /// Opportunistically migrate `ptrace_deferred_sig` into `rt_sigqueue` (or
    /// into `ptrace_injected_sig` once that slot is free) so it remains visible
    /// to pending-signal queries and normal delivery.
    pub(crate) fn drain_ptrace_deferred_signal(&mut self) {
        if let Some((def_sig, def_si)) = self.ptrace_deferred_sig {
            if self.requeue_ptrace_blocked_signal(def_sig, def_si) {
                self.ptrace_deferred_sig = None;
            } else if self.ptrace_injected_sig.is_none() {
                self.ptrace_deferred_sig = None;
                self.ptrace_injected_sig = Some(def_sig);
                self.ptrace_injected_siginfo = Some(def_si);
            }
        }
    }

    /// Clear `ptrace_injected_sig`/`ptrace_injected_siginfo` after consuming or
    /// migrating it, and immediately promote any `ptrace_deferred_sig`.
    #[inline]
    pub(crate) fn consume_ptrace_injected(&mut self) {
        self.ptrace_injected_sig = None;
        self.ptrace_injected_siginfo = None;
        self.drain_ptrace_deferred_signal();
    }

    /// Stage `(sig, info)` into `ptrace_injected_sig`/`ptrace_injected_siginfo`
    /// while preserving any previously deferred blocked signal (spilling it
    /// into `ptrace_deferred_sig` when `rt_sigqueue` is full so neither signal
    /// nor its payload can be lost).
    pub(crate) fn stage_ptrace_restored_signal(
        &mut self,
        sig: crate::signal::Signal,
        info: crate::signal::SigInfo,
    ) {
        if let Some(prev_sig) = self.ptrace_injected_sig.take() {
            let prev_si = self
                .ptrace_injected_siginfo
                .take()
                .unwrap_or_else(|| crate::signal::SigInfo::default_for(prev_sig));
            if !self.requeue_ptrace_blocked_signal(prev_sig, prev_si) {
                if let Some((old_sig, old_si)) = self.ptrace_deferred_sig.take() {
                    let _ = self.requeue_ptrace_blocked_signal(old_sig, old_si);
                }
                self.ptrace_deferred_sig = Some((prev_sig, prev_si));
            }
        }
        self.ptrace_injected_sig = Some(sig);
        self.ptrace_injected_siginfo = Some(info);
    }

    /// N2.6a: atomically dequeue one pending signal matching `mask` (regardless
    /// of whether it is currently blocked) for `rt_sigtimedwait(2)`.
    /// Pending signal bitmask including any blocked/deferred signal retained in
    /// `ptrace_injected_sig` or `ptrace_deferred_sig` when `rt_sigqueue` was full.
    #[inline]
    pub(crate) fn pending_bits_with_ptrace(&self) -> u64 {
        self.pending_bits() | self.ptrace_pending_bits()
    }

    pub(crate) fn take_pending_for_sigwait(
        &mut self,
        mask: u64,
    ) -> Option<(crate::signal::Signal, crate::signal::SigInfo)> {
        let mut candidates = self.pending_bits_with_ptrace() & mask;
        while let Some(sig) = crate::signal::select_lowest_deliverable(candidates) {
            candidates &= !sig.bit();
            if (self.pending_bits() & sig.bit()) != 0 && self.claim_pending(sig) {
                let info = self.consume_own_pending(sig);
                return Some((sig, info));
            }
            if self.ptrace_injected_sig == Some(sig) {
                let info = self
                    .ptrace_injected_siginfo
                    .take()
                    .unwrap_or_else(|| crate::signal::SigInfo::default_for(sig));
                self.consume_ptrace_injected();
                return Some((sig, info));
            }
            if let Some((def_sig, def_si)) = self.ptrace_deferred_sig {
                if def_sig == sig {
                    self.ptrace_deferred_sig = None;
                    return Some((def_sig, def_si));
                }
            }
        }
        None
    }

    /// N4.3: Re-queue a signal popped by `signalfd(2)` read if user `copyout`
    /// faults (`EFAULT`), ensuring zero lost signals without duplicating
    /// standard (non-RT) signals in `rt_sigqueue`.
    pub(crate) fn requeue_signalfd_rollback(
        &mut self,
        signal: crate::signal::Signal,
        info: crate::signal::SigInfo,
    ) {
        if signal.is_realtime() || !self.rt_sigqueue.has_signal(signal) {
            if self.rt_sigqueue.push(info).is_err() {
                if self.ptrace_injected_sig.is_none() {
                    self.ptrace_injected_sig = Some(signal);
                    self.ptrace_injected_siginfo = Some(info);
                    return;
                }
                if self.ptrace_deferred_sig.is_none() {
                    self.ptrace_deferred_sig = Some((signal, info));
                    return;
                }
            }
        }
        self.pending_signals.set(signal);
    }

    /// Wave 4: Try to requeue a blocked debugger signal substitution into the
    /// tracee's thread-private pending set + `rt_sigqueue` (Linux `ptrace_signal`
    /// requeue), exposing it to `rt_sigpending` / `rt_sigtimedwait` and preserving
    /// it across subsequent stops while keeping distinct real-time instances separate.
    ///
    /// Returns `true` when queued into `pending_signals`/`rt_sigqueue`, or `false`
    /// when `rt_sigqueue` has no capacity left (caller retains the instance in
    /// `ptrace_injected_sig`/`ptrace_injected_siginfo` until a slot opens).
    pub(crate) fn requeue_ptrace_blocked_signal(
        &mut self,
        signal: crate::signal::Signal,
        info: crate::signal::SigInfo,
    ) -> bool {
        if signal.is_realtime() {
            let need_prior_default =
                self.pending_signals.is_pending(signal) && !self.rt_sigqueue.has_signal(signal);
            let needed = if need_prior_default { 2 } else { 1 };
            if self.rt_sigqueue.len() + needed > crate::signal::MAX_QUEUED_RT_SIGNALS {
                return false;
            }
            if need_prior_default
                && self
                    .rt_sigqueue
                    .push(crate::signal::SigInfo::default_for(signal))
                    .is_err()
            {
                return false;
            }
            if self.rt_sigqueue.push(info).is_err() {
                return false;
            }
            self.pending_signals.set(signal);
            true
        } else {
            if !self.rt_sigqueue.has_signal(signal) && self.rt_sigqueue.push(info).is_err() {
                return false;
            }
            self.pending_signals.set(signal);
            true
        }
    }

    /// GAP-5 G7 (review D3, Linux `recalc_sigpending` with
    /// `retarget_shared_pending`): run after this task's mask or handler state
    /// changed. Claimed group signals it now blocks go back to the group, and
    /// it stays chosen only for group signals it can take now: unblocked ones,
    /// and none while it runs a handler (frames do not nest here, so a caught
    /// signal waits until the handler returns). With `mark` (a mask the task
    /// itself installs: `rt_sigprocmask`, `ppoll`, `pselect6`) it also becomes
    /// chosen for every group signal it can take, as Linux `set_current_blocked`
    /// does, so a wait that opens the mask for an already queued signal returns
    /// at once. Returns whether another member must be chosen for signals this
    /// task gave up or handed back: call `retarget_shared_signals` after the
    /// lock is released.
    pub(crate) fn recalc_shared_signals(&mut self, mark: bool) -> bool {
        let returned = self.return_claimed_signals(self.blocked);
        let shared = self.thread_group.shared_pending();
        let takeable = if self.in_signal_handler {
            0
        } else {
            shared & !self.blocked
        };
        let given_up = self.shared_chosen & shared & !takeable;
        self.shared_chosen = if mark {
            takeable
        } else {
            self.shared_chosen & takeable
        };
        returned != 0 || given_up != 0
    }

    /// GAP-5 G7 (review D3): put claimed-but-undelivered group signals in
    /// `mask` back into the group set. Returns the bits moved.
    pub(crate) fn return_claimed_signals(&mut self, mask: u64) -> u64 {
        let back = self.pending_signals.bits() & self.group_claimed & mask;
        self.group_claimed &= !mask;
        if back != 0 {
            self.pending_signals
                .replace_bits(self.pending_signals.bits() & !back);
            self.thread_group
                .return_shared_entries(back, &mut self.rt_sigqueue);
        }
        back
    }

    pub(crate) fn apply_capability_cloexec(&mut self) {
        self.cap_table.apply_cloexec();
    }

    /// Adopt accounting for a freshly loaded boot image into an unscheduled PCB.
    ///
    /// `load_elf` has already hard-charged the image data to this process's
    /// cgroup (the boot caller passes cgroup 0). Intermediate page-table frames
    /// are knowable only after mapping, so they receive the same forced kmem
    /// charge and provenance fold used by the normal exec success transaction.
    ///
    /// # Contract
    ///
    /// The process must be unscheduled, own a fresh nonzero address space, and
    /// have no prior image accounting. No fallible operation may follow this
    /// commit before the setup receipt is disarmed; its rollback path routes
    /// through `free_process_resources`, which releases both accounting lanes.
    /// Fallibly wrap a boot-loaded ELF image's segment spans in an immutable
    /// shared `Arc` BEFORE taking the PCB lock or committing image accounting.
    /// Consumes `load_result.loaded_segments`; on OOM the caller rolls back the
    /// entire uncommitted boot setup.
    pub fn prepare_boot_elf_segments(
        load_result: &mut crate::elf_loader::ElfLoadResult,
    ) -> Result<Option<Arc<Vec<(usize, usize)>>>, ()> {
        if load_result.loaded_segments.is_empty() {
            return Ok(None);
        }
        let segs = core::mem::take(&mut load_result.loaded_segments);
        match Arc::try_new(segs) {
            Ok(arc) => Ok(Some(arc)),
            Err(_) => Err(()),
        }
    }

    pub fn commit_boot_loaded_image_accounting(
        &mut self,
        load_result: &crate::elf_loader::ElfLoadResult,
        elf_segments: Option<Arc<Vec<(usize, usize)>>>,
    ) {
        assert_ne!(
            self.memory_space, 0,
            "boot image requires an owned address space"
        );
        let mut mm = self.mm.lock();
        assert_eq!(
            mm.elf_charged_bytes, 0,
            "boot image accounting committed twice"
        );
        assert_eq!(mm.pt_charged_bytes, 0, "boot PT accounting committed twice");

        let pt_bytes = (load_result.pt_frames.len() as u64).saturating_mul(0x1000);
        if pt_bytes > 0 {
            crate::cgroup::charge_memory_forced(self.cgroup_id, pt_bytes);
            mm.record_pt_charge(&load_result.pt_frames);
        }
        mm.elf_charged_bytes = load_result.charged_bytes;
        mm.elf_segments = elf_segments;
        mm.stack_floor_committed = load_result.stack_floor as usize;
        mm.stack_top = load_result.stack_top as usize;
        mm.vvar_va = load_result.vvar_va;
        mm.vdso_va = load_result.vdso_va;
        mm.brk_start = load_result.brk_start;
        mm.brk = load_result.brk_start;
    }

    /// Check a VFS authorization snapshot. Operation-spanning callers already
    /// own a `CredentialAuthorization`, so reopening reader admission here can
    /// deadlock behind a queued writer and is unnecessary.
    #[inline]
    pub fn cred_generation_is_current(&self, expected: u64) -> bool {
        self.credentials.generation() == expected
    }
}

/// RF178-33 executable probe for scheduler wait-lifecycle accounting.
///
/// Uses injected ticks so a green boot cannot hide epoch drift behind timing.
pub fn run_ready_aging_self_test() {
    let mut proc = Process::new(0x17_833, 1, String::from("rf178-33-aging"), 100);

    proc.enter_running_at(10);
    proc.wait_ticks = 77;
    proc.wait_age_tick = 10;
    proc.enter_ready_at(100);
    assert_eq!(proc.state, ProcessState::Ready);
    assert_eq!((proc.wait_ticks, proc.wait_age_tick), (0, 100));

    proc.age_wait_ticks_to(150);
    assert_eq!(proc.wait_ticks, 50);
    proc.age_wait_ticks_to(150);
    assert_eq!(proc.wait_ticks, 50, "same-tick aging must be idempotent");

    // A Ready-to-Ready move is migration/rebucketing, not a new wait epoch.
    proc.enter_ready_at(175);
    assert_eq!((proc.wait_ticks, proc.wait_age_tick), (50, 150));

    proc.enter_running_at(200);
    proc.age_wait_ticks_to(250);
    assert_eq!((proc.wait_ticks, proc.wait_age_tick), (0, 200));

    proc.enter_blocked_at(300);
    proc.age_wait_ticks_to(450);
    assert_eq!((proc.wait_ticks, proc.wait_age_tick), (0, 300));
    proc.enter_ready_at(450);
    proc.age_wait_ticks_to(475);
    assert_eq!(
        proc.wait_ticks, 25,
        "blocked time must not become Ready wait"
    );

    proc.enter_ready_at(500);
    proc.stopped = true;
    proc.wait_ticks = 19;
    proc.wait_age_tick = 500;
    proc.age_wait_ticks_to(600);
    assert_eq!(
        proc.wait_ticks, 19,
        "stopped time must not earn aging credit"
    );
    proc.enter_ready_at(600);
    proc.stopped = false;
    proc.age_wait_ticks_to(625);
    assert_eq!(proc.wait_ticks, 25);

    proc.enter_ready_at(700);
    proc.wait_ticks = 11;
    proc.wait_age_tick = 700;
    proc.on_cpu.store(true, Ordering::Release);
    proc.age_wait_ticks_to(800);
    assert_eq!(
        proc.wait_ticks, 11,
        "Ready+on_cpu must not earn wait credit"
    );
    proc.enter_ready_at(800);
    proc.on_cpu.store(false, Ordering::Release);
    proc.age_wait_ticks_to(825);
    assert_eq!(proc.wait_ticks, 25);

    // Sparse scans fold every complete period and keep the exact remainder.
    proc.priority = 100;
    proc.base_dynamic_priority = 110;
    proc.dynamic_priority = 110;
    proc.wait_ticks = 250;
    proc.check_and_boost_starved();
    assert_eq!(proc.base_dynamic_priority, 108);
    assert_eq!(proc.dynamic_priority, 108);
    assert_eq!(proc.wait_ticks, 50);

    // Complete periods are consumed at the policy floor; only the remainder
    // survives, exactly as repeated one-period checks would produce.
    proc.base_dynamic_priority = proc.priority;
    proc.dynamic_priority = proc.priority;
    proc.wait_ticks = 250;
    proc.check_and_boost_starved();
    assert_eq!(proc.wait_ticks, 50);

    // Limited headroom still consumes the full quotient, not merely the one
    // period that could alter priority.
    proc.base_dynamic_priority = proc.priority + 1;
    proc.dynamic_priority = proc.priority + 1;
    proc.wait_ticks = 250;
    proc.check_and_boost_starved();
    assert_eq!(proc.base_dynamic_priority, proc.priority);
    assert_eq!(proc.wait_ticks, 50);
}

/// R180-23 executable probe: a migration snapshot must include FD charges
/// owned by in-flight open reservations as well as installed descriptors.
pub fn run_fd_charge_migration_self_test() {
    let mut proc = Process::new(0x180_2301, 1, String::from("r180-23-fd-migration"), 120);
    proc.files.lock().fds_charged_count = 3;
    proc.files.lock().fd_reservations_charged_count = 2;
    assert_eq!(
        proc.total_fd_charge_count(),
        5,
        "migration must transfer installed and reserved FD charges"
    );
    proc.files.lock().fd_reservations_charged_count = 0;
    assert_eq!(proc.total_fd_charge_count(), 3);

    // F_DUPFD lower-bound scans include 0..2 when explicitly requested and
    // never collide with an in-flight open reservation.
    assert_eq!(proc.next_available_fd_from(0), Some(0));
    assert!(!proc.files.lock().set_fd_reserved(4, true));
    assert_eq!(proc.next_available_fd_from(4), Some(5));
    assert!(proc.files.lock().set_fd_reserved(4, false));
    assert_eq!(proc.next_available_fd_from(4), Some(4));
    assert_eq!(proc.next_available_fd_from(MAX_FD), None);
}

/// Public task-name bound used by fork/clone snapshots.
pub const PROCESS_NAME_MAX: usize = 256;

/// Heap-free name snapshot. User-triggered fork/clone builds this while the
/// parent PCB is locked, then the PCB constructor admits and allocates String
/// storage after all process-creation reservations are in place.
#[derive(Clone, Copy)]
pub struct ProcessNameSnapshot {
    bytes: [u8; PROCESS_NAME_MAX],
    len: usize,
}

impl ProcessNameSnapshot {
    pub fn from_parts(base: &str, suffix: &str) -> Self {
        let mut bytes = [0u8; PROCESS_NAME_MAX];
        let mut suffix_len = suffix.len().min(PROCESS_NAME_MAX);
        while !suffix.is_char_boundary(suffix_len) {
            suffix_len -= 1;
        }
        let mut base_len = base.len().min(PROCESS_NAME_MAX - suffix_len);
        while !base.is_char_boundary(base_len) {
            base_len -= 1;
        }
        bytes[..base_len].copy_from_slice(&base.as_bytes()[..base_len]);
        bytes[base_len..base_len + suffix_len].copy_from_slice(&suffix.as_bytes()[..suffix_len]);
        Self {
            bytes,
            len: base_len + suffix_len,
        }
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len])
            .expect("ProcessNameSnapshot is copied only at UTF-8 boundaries")
    }

    pub fn from_sanitized_ascii(bytes: &[u8]) -> Self {
        let mut snapshot = Self {
            bytes: [0u8; PROCESS_NAME_MAX],
            len: bytes.len().min(PROCESS_NAME_MAX),
        };
        for (dst, &src) in snapshot.bytes[..snapshot.len].iter_mut().zip(bytes.iter()) {
            *dst = if (0x20..0x7f).contains(&src) {
                src
            } else {
                b'?'
            };
        }
        snapshot
    }
}

pub struct PreparedProcessName {
    name: String,
    reservation: HeapReservation,
}

impl PreparedProcessName {
    pub fn try_new(snapshot: ProcessNameSnapshot) -> Result<Self, ProcessCreateError> {
        let estimated = vec_charge_bytes::<u8>(snapshot.as_str().len())
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let mut reservation = try_reserve_heap(HeapClass::CoreProcess, estimated)
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let mut name = String::new();
        name.try_reserve_exact(snapshot.as_str().len())
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        reservation
            .resize(
                vec_charge_bytes::<u8>(name.capacity())
                    .map_err(|_| ProcessCreateError::OutOfMemory)?,
            )
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        name.push_str(snapshot.as_str());
        Ok(Self { name, reservation })
    }
}

/// N4: Immutable heap-admitted `/proc/[pid]/exe` payload shared via `Arc` across
/// `fork`/`clone` so process creation incurs zero heap allocation for `exe_path`.
/// Field order: `path` drops before `_charge` so heap release precedes uncharge.
pub struct ExePathEntry {
    path: String,
    file: Option<Arc<dyn crate::fs_context::FsExecFileHandle>>,
    _charge: HeapCharge,
}

impl core::fmt::Debug for ExePathEntry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExePathEntry")
            .field("path", &self.path)
            .field("has_file", &self.file.is_some())
            .finish()
    }
}

impl ExePathEntry {
    #[inline]
    pub fn as_str(&self) -> &str {
        self.path.as_str()
    }

    #[inline]
    pub fn file_handle(&self) -> Option<&Arc<dyn crate::fs_context::FsExecFileHandle>> {
        self.file.as_ref()
    }
}

/// N4: Fallibly heap-admitted `/proc/[pid]/exe` identity staged before exec PONR.
pub struct PreparedExePath {
    entry: Arc<ExePathEntry>,
}

impl PreparedExePath {
    pub fn try_new(
        raw: &str,
        file: Option<Arc<dyn crate::fs_context::FsExecFileHandle>>,
    ) -> Result<Self, ProcessCreateError> {
        let arc_bytes =
            mm::arc_charge_bytes::<ExePathEntry>().map_err(|_| ProcessCreateError::OutOfMemory)?;
        let str_est =
            vec_charge_bytes::<u8>(raw.len()).map_err(|_| ProcessCreateError::OutOfMemory)?;
        let total_est = arc_bytes
            .checked_add(str_est)
            .ok_or(ProcessCreateError::OutOfMemory)?;
        let mut reservation = try_reserve_heap(HeapClass::CoreProcess, total_est)
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let mut path = String::new();
        path.try_reserve_exact(raw.len())
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let str_actual =
            vec_charge_bytes::<u8>(path.capacity()).map_err(|_| ProcessCreateError::OutOfMemory)?;
        let total_actual = arc_bytes
            .checked_add(str_actual)
            .ok_or(ProcessCreateError::OutOfMemory)?;
        reservation
            .resize(total_actual)
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        path.push_str(raw);
        let charge = reservation
            .commit()
            .map_err(|_| ProcessCreateError::OutOfMemory)?;
        let entry = Arc::try_new(ExePathEntry {
            path,
            file,
            _charge: charge,
        })
        .map_err(|_| ProcessCreateError::OutOfMemory)?;
        Ok(Self { entry })
    }
}

pub trait IntoProcessNameSnapshot {
    fn into_process_name_snapshot(self) -> ProcessNameSnapshot;
}

impl IntoProcessNameSnapshot for ProcessNameSnapshot {
    fn into_process_name_snapshot(self) -> ProcessNameSnapshot {
        self
    }
}

impl IntoProcessNameSnapshot for String {
    fn into_process_name_snapshot(self) -> ProcessNameSnapshot {
        ProcessNameSnapshot::from_parts(&self, "")
    }
}

impl IntoProcessNameSnapshot for &str {
    fn into_process_name_snapshot(self) -> ProcessNameSnapshot {
        ProcessNameSnapshot::from_parts(self, "")
    }
}

/// 根据优先级计算时间片（毫秒）
fn calculate_time_slice(priority: Priority) -> u32 {
    // 优先级越高，时间片越长
    // 优先级0-99: 100-200ms
    // 优先级100-139: 10-100ms
    if priority < 100 {
        200 - priority as u32
    } else {
        140 - priority as u32
    }
}

/// F.2: 根据优先级和 cgroup cpu_weight 计算时间片
///
/// Scales base time slice by cgroup weight:
/// - weight=100 (default): no change
/// - weight=200: 2x time slice (more CPU time)
/// - weight=50: 0.5x time slice (less CPU time)
///
/// Clamps result to [1, 300]ms.
fn calculate_time_slice_with_cgroup(priority: Priority, cgroup_id: crate::cgroup::CgroupId) -> u32 {
    let base = calculate_time_slice(priority);
    let weight = crate::cgroup::get_effective_cpu_weight(cgroup_id);

    // Scale: new_slice = base * weight / 100
    // Use u64 to avoid overflow during multiplication
    let scaled = (base as u64 * weight as u64) / 100;

    // RF178-33: keep the final, weight-scaled slice above the IRQ-scan cadence floor.
    // Upper bound reduced from 1000ms to 300ms to prevent excessive starvation
    // of peer cgroups when high weights (e.g., 10000) are configured.
    scaled.clamp(1, 300) as u32
}

/// Atomic count of live `Some(_)` slots currently published in `PROCESS_TABLE`.
/// Updated only under `PROCESS_TABLE.lock()`, so readers (such as `sysinfo(2)`)
/// can observe the process count in O(1) without locking `PROCESS_TABLE` and
/// every PCB.
static LIVE_PROCESS_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub fn live_process_count() -> usize {
    LIVE_PROCESS_COUNT.load(Ordering::Acquire)
}

/// Caller must hold `PROCESS_TABLE.lock()` and have just transitioned a slot
/// from `None` to `Some(_)`.
#[inline]
pub(crate) fn note_process_table_insert_locked() {
    let next = LIVE_PROCESS_COUNT.load(Ordering::Relaxed).saturating_add(1);
    LIVE_PROCESS_COUNT.store(next, Ordering::Release);
}

/// Caller must hold `PROCESS_TABLE.lock()` and have just transitioned a slot
/// from `Some(_)` to `None`.
#[inline]
pub(crate) fn note_process_table_remove_locked() {
    let next = LIVE_PROCESS_COUNT.load(Ordering::Relaxed).saturating_sub(1);
    LIVE_PROCESS_COUNT.store(next, Ordering::Release);
}

/// 全局进程表
///
/// 使用 Option<Arc<Mutex<Process>>> 以支持 PID 作为直接索引。
/// 索引 0 保留为空（PID 从 1 开始），实际进程存储在其 PID 对应的索引位置。
lazy_static::lazy_static! {
    pub static ref PROCESS_TABLE: OwnerCpuRwLock<AdmittedVec<Option<ProcessArc>>> =
        OwnerCpuRwLock::new(AdmittedVec::new(HeapClass::CoreProcess));
    /// H.3 KPTI: Per-CPU CR3 update callback (bridges kernel_core → arch)
    /// 缓存引导时的 CR3 值，用于内核进程或 memory_space == 0 的情况
    static ref BOOT_CR3: (PhysFrame<Size4KiB>, Cr3Flags) = Cr3::read();
}

/// Lock-free boot-time-once subsystem callbacks (eliminates global spinlock
/// traffic across all CPUs during fork, exit, and zombie reap).
static SCHEDULER_CLEANUP: spin::Once<SchedulerCleanupCallback> = spin::Once::new();
static IPC_CLEANUP: spin::Once<IpcCleanupCallback> = spin::Once::new();
static ROBUST_FUTEX_CLEANUP: spin::Once<RobustFutexCleanupCallback> = spin::Once::new();
/// R180-19: scheduler admission is registered as one atomic callback set so
/// a permit can never be born without matching commit/cancel operations.
static SCHEDULER_ADMISSION: spin::Once<SchedulerAdmissionCallbacks> = spin::Once::new();
/// Futex 唤醒回调（用于 clear_child_tid）
static FUTEX_WAKE: spin::Once<FutexWakeCallback> = spin::Once::new();
/// GAP-5 futex parity (review F7): exec's futex key-space drop.
static FUTEX_EXEC: spin::Once<FutexExecCallback> = spin::Once::new();
/// E.5 Cpuset: Task joined callback (for fork/clone)
static CPUSET_TASK_JOINED: spin::Once<CpusetTaskJoinedCallback> = spin::Once::new();
/// E.5 Cpuset: Task left callback (for process exit)
static CPUSET_TASK_LEFT: spin::Once<CpusetTaskLeftCallback> = spin::Once::new();

/// Issue #109 §4.2: lock-free cached physical address of the boot PML4 root.
///
/// Latched once in `process::init()` (and lazily on first `boot_cr3_template()`
/// read) so hot `usercopy` paths can reject `boot_cr3` in O(1) without taking
/// any `lazy_static` initialization fence or walking 4-level page tables.
static BOOT_CR3_PHYS: AtomicU64 = AtomicU64::new(0);

/// Return the immutable boot page-table template used to construct fresh
/// address spaces. Callers must copy the pair and never mutate the root.
pub(crate) fn boot_cr3_template() -> (PhysFrame<Size4KiB>, Cr3Flags) {
    let pair = *BOOT_CR3;
    let phys = pair.0.start_address().as_u64() & !0x0FFF;
    if BOOT_CR3_PHYS.load(Ordering::Relaxed) == 0 {
        BOOT_CR3_PHYS.store(phys, Ordering::Release);
    }
    pair
}

/// Issue #109 §4.2: return the canonical physical address of the boot PML4
/// root, or 0 if `process::init()` has not yet latched it.
#[inline(always)]
pub(crate) fn boot_cr3_phys() -> u64 {
    BOOT_CR3_PHYS.load(Ordering::Acquire)
}

/// Detach the process-table backing when no published PCB remains.
///
/// RF180-44: this function runs while `PROCESS_TABLE` is held, so it may only
/// mutate and detach storage. The returned owner must be dropped after the
/// caller releases the table lock; its destructor physically deallocates the
/// backing before releasing the corresponding whole-heap charge.
#[must_use = "retired process-table backing must be dropped after PROCESS_TABLE unlock"]
pub(crate) fn reclaim_empty_process_table(
    table: &mut AdmittedVec<Option<ProcessArc>>,
) -> Option<RetiredAdmittedVecCapacity<Option<ProcessArc>>> {
    if table.iter().all(Option::is_none) {
        // Every element is `None`, so clearing cannot run an Arc destructor.
        table.clear_retaining_capacity();
        table.take_empty_capacity()
    } else {
        None
    }
}

/// RF180-44 executable proof that process-table backing retirement is split
/// into an allocation-free locked phase and an out-of-lock destruction phase.
pub fn run_process_table_retirement_self_test() {
    let before = mm::heap_class_snapshot(HeapClass::CoreProcess);
    let table = Mutex::new(AdmittedVec::<Option<ProcessArc>>::new(
        HeapClass::CoreProcess,
    ));

    let retired = {
        let mut table = table.lock();
        table
            .try_reserve_exact(4)
            .expect("RF180-44 process-table fixture backing");
        table
            .push_reserved(None)
            .unwrap_or_else(|_| panic!("RF180-44 process-table fixture capacity vanished"));
        let live = mm::heap_class_snapshot(HeapClass::CoreProcess);
        assert!(live.committed_bytes > before.committed_bytes);

        let retired = reclaim_empty_process_table(&mut table)
            .expect("RF180-44 empty process table must detach its backing");
        assert!(table.is_empty());
        assert_eq!(table.capacity(), 0);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::CoreProcess),
            live,
            "RF180-44 locked detach must not deallocate or uncharge"
        );
        retired
    };

    let detached = mm::heap_class_snapshot(HeapClass::CoreProcess);
    assert!(detached.committed_bytes > before.committed_bytes);
    drop(retired);
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::CoreProcess),
        before,
        "RF180-44 retired backing must deallocate before returning admission"
    );
}

/// D2-ARC: self-test for the ProcessRegistryTransaction API. Every enforcement leg
/// runs against a PRIVATE table fixture (never the global PROCESS_TABLE), then one
/// read-only graceful-skip probe of the live table. RF180-40/44 discipline: the
/// CoreProcess heap-class charge is asserted to restore EXACTLY after the fixture
/// drops. All visit closures are alloc-free; no klog occurs while any lock is held.
pub fn run_process_registry_txn_self_test() {
    const SENTINEL: usize = 0xD2A2_C000;
    const OTHER_SPACE: usize = 0x0E11_5000;
    let before = mm::heap_class_snapshot(HeapClass::CoreProcess);
    {
        let table = OwnerCpuRwLock::new(AdmittedVec::<Option<ProcessArc>>::new(
            HeapClass::CoreProcess,
        ));
        {
            let mut t = table.lock();
            t.try_reserve_exact(6).expect("D2-ARC fixture backing");
            t.push_reserved(None)
                .unwrap_or_else(|_| panic!("D2-ARC fixture slot 0"));
            for pid in 1..=5usize {
                let arc = Process::try_new_pcb(
                    pid,
                    1,
                    ProcessNameSnapshot::from_parts("d2arc-txn-fixture", ""),
                    120,
                )
                .expect("D2-ARC fixture pcb");
                t.push_reserved(Some(arc))
                    .unwrap_or_else(|_| panic!("D2-ARC fixture slot"));
            }
            // Stage tgid/space/state:
            //   pid 1,2: tgid 1, SENTINEL, live   (thread group)
            //   pid 3:   tgid 1, SENTINEL, Zombie (share-count includes; recount excludes)
            //   pid 4:   tgid 4, SENTINEL, live   (pure CLONE_VM sibling)
            //   pid 5:   tgid 5, OTHER,    live   (neither)
            for pid in 1..=5usize {
                if let Some(Some(arc)) = t.get(pid) {
                    let mut g = arc.lock();
                    match pid {
                        1 | 2 => {
                            g.tgid = 1;
                            g.memory_space = SENTINEL;
                            g.state = ProcessState::Ready;
                        }
                        3 => {
                            g.tgid = 1;
                            g.memory_space = SENTINEL;
                            g.state = ProcessState::Zombie;
                        }
                        4 => {
                            g.tgid = 4;
                            g.memory_space = SENTINEL;
                            g.state = ProcessState::Ready;
                        }
                        _ => {
                            g.tgid = 5;
                            g.memory_space = OTHER_SPACE;
                            g.state = ProcessState::Ready;
                        }
                    }
                }
            }
        }

        // Leg 1: happy-path scan visits exactly the 5 live slots.
        let n = with_registry_txn_on(&table, |txn| {
            let mut n = 0usize;
            txn.try_visit_all_except(None, |_p, _| n += 1)?;
            Ok(n)
        })
        .expect("D2-ARC leg1");
        assert_eq!(n, 5, "D2-ARC leg1: happy scan visits all live slots");

        // Leg 2: guard + scan composition (held pid skipped, contains() true).
        with_registry_txn_on(&table, |txn| {
            let _g1 = txn.try_lock_process(1)?;
            assert!(txn.contains(1), "D2-ARC leg2: contains(held) true");
            let mut n = 0usize;
            txn.try_visit_all_except(None, |_p, _| n += 1)?;
            assert_eq!(n, 4, "D2-ARC leg2: scan skips the txn-held pid");
            Ok(())
        })
        .expect("D2-ARC leg2");

        // Leg 3: same-pid re-lock → OrderViolation.
        with_registry_txn_on(&table, |txn| {
            let _g2 = txn.try_lock_process(2)?;
            assert_eq!(
                txn.try_lock_process(2).err(),
                Some(RegistryTxnError::OrderViolation),
                "D2-ARC leg3: same-pid re-lock rejected"
            );
            Ok(())
        })
        .expect("D2-ARC leg3");

        // Leg 4: descending-order → OrderViolation; legal re-lock after drop.
        with_registry_txn_on(&table, |txn| {
            {
                let _g3 = txn.try_lock_process(3)?;
                assert_eq!(
                    txn.try_lock_process(1).err(),
                    Some(RegistryTxnError::OrderViolation),
                    "D2-ARC leg4: descending-order rejected"
                );
            }
            // g3 dropped → pid 3 re-lockable.
            let _g3b = txn.try_lock_process(3)?;
            Ok(())
        })
        .expect("D2-ARC leg4");

        // Leg 5: guard cap → TooManyGuards on the 5th simultaneous guard.
        with_registry_txn_on(&table, |txn| {
            let _a = txn.try_lock_process(1)?;
            let _b = txn.try_lock_process(2)?;
            let _c = txn.try_lock_process(3)?;
            let _d = txn.try_lock_process(4)?;
            assert_eq!(
                txn.try_lock_process(5).err(),
                Some(RegistryTxnError::TooManyGuards),
                "D2-ARC leg5: guard cap enforced"
            );
            Ok(())
        })
        .expect("D2-ARC leg5");

        // Leg 6: sibling contention → clean abort, no leaked locks.
        {
            let external = {
                let t = table.lock();
                t.get(4).and_then(|s| s.clone()).expect("D2-ARC pid4 arc")
            };
            let held = external.lock(); // hold pid 4's inner externally
            let r = with_registry_txn_on(&table, |txn| {
                let mut n = 0usize;
                txn.try_visit_all_except(None, |_p, _| n += 1)?;
                Ok(n)
            });
            assert_eq!(
                r.err(),
                Some(RegistryTxnError::Contention),
                "D2-ARC leg6: scan aborts on contention"
            );
            drop(held);
            assert!(
                table.try_lock().is_some(),
                "D2-ARC leg6: table free after abort"
            );
            let t = table.lock();
            for pid in 1..=5usize {
                if let Some(Some(arc)) = t.get(pid) {
                    assert!(
                        arc.try_lock().is_some(),
                        "D2-ARC leg6: no leaked PCB lock after abort"
                    );
                }
            }
        }

        // Leg 7: guard release on early Err return from the closure.
        let r: Result<(), RegistryTxnError> = with_registry_txn_on(&table, |txn| {
            let _g = txn.try_lock_process(2)?;
            Err(RegistryTxnError::NotFound)
        });
        assert_eq!(
            r.err(),
            Some(RegistryTxnError::NotFound),
            "D2-ARC leg7: early Err propagates"
        );
        {
            let t = table.lock();
            if let Some(Some(arc)) = t.get(2) {
                assert!(
                    arc.try_lock().is_some(),
                    "D2-ARC leg7: guard released on early return"
                );
            }
        }

        // Leg 8: table contention → Contention without deadlock.
        {
            let held = table.lock();
            let r = with_registry_txn_on(&table, |txn| txn.try_visit_all_except(None, |_p, _| {}));
            assert_eq!(
                r.err(),
                Some(RegistryTxnError::Contention),
                "D2-ARC leg8: table contention aborts"
            );
            drop(held);
        }

        // Leg 9a: share-count shape (mirrors try_address_space_share_count_holding —
        // includes Zombie, excludes Terminated). skip pid 1; SENTINEL live-or-zombie:
        // pids 2,3(Zombie),4 = 3; + contains(1) = 4.
        let share = with_registry_txn_on(&table, |txn| {
            let mut c = 0usize;
            txn.try_visit_all_except(Some(1), |_p, p| {
                if p.memory_space == SENTINEL && p.state != ProcessState::Terminated {
                    c += 1;
                }
            })?;
            if txn.contains(1) {
                c += 1;
            }
            // NotFound on the empty slot 0.
            assert_eq!(
                txn.try_lock_process(0).err(),
                Some(RegistryTxnError::NotFound),
                "D2-ARC leg9: NotFound on empty slot"
            );
            Ok(c)
        })
        .expect("D2-ARC leg9a");
        assert_eq!(
            share, 4,
            "D2-ARC leg9a: share-count shape (Zombie included)"
        );

        // Leg 9b: seccomp-recount shape (mirrors try_seccomp_isolation_recount_holding
        // — excludes Zombie+Terminated; threads = same tgid, vm = diff tgid same space).
        // held_tgid=1, skip pid 1: threads = pid 2 (+contains(1)) = 2; vm = pid 4 = 1.
        let (threads, vm) = with_registry_txn_on(&table, |txn| {
            let mut threads = 0usize;
            let mut vm = 0usize;
            txn.try_visit_all_except(Some(1), |_p, p| {
                if matches!(p.state, ProcessState::Zombie | ProcessState::Terminated) {
                    return;
                }
                if p.tgid == 1 {
                    threads += 1;
                } else if p.memory_space == SENTINEL {
                    vm += 1;
                }
            })?;
            if txn.contains(1) {
                threads += 1;
            }
            Ok((threads, vm))
        })
        .expect("D2-ARC leg9b");
        assert_eq!(
            (threads, vm),
            (2, 1),
            "D2-ARC leg9b: recount shape (threads/vm split, Zombie excluded)"
        );
    }

    // Leg 10: exact CoreProcess charge restoration after the fixture drops.
    assert_eq!(
        mm::heap_class_snapshot(HeapClass::CoreProcess),
        before,
        "D2-ARC leg10: fixture must restore CoreProcess charge exactly"
    );

    // Read-only probe of the LIVE global table — graceful-skip on contention, never
    // fails boot. klog only AFTER the txn returns (never under a held lock).
    match with_process_registry_txn(|txn| {
        let mut n = 0usize;
        txn.try_visit_all_except(None, |_p, _| n += 1)?;
        Ok(n)
    }) {
        Ok(n) => klog!(Info, "[D2-ARC] live-table txn probe ok ({} live PCBs)", n),
        Err(_) => klog!(Warn, "[D2-ARC] live-table txn probe skipped (contention)"),
    }
}

/// RF178-33: installed once during boot, then read lock-free from the
/// timer-return context-switch path.
static KPTI_CR3_UPDATE: Once<KptiCr3UpdateCallback> = Once::new();

/// R67-4 FIX: Per-CPU storage for current process ID.
///
/// Each CPU tracks its own currently running process. This prevents race
/// conditions where multiple CPUs could interfere with each other's
/// current process state.
///
/// R91-1 FIX: Uses AtomicUsize instead of Mutex<Option<ProcessId>> to eliminate
/// IRQ deadlock. Timer ISR calls current_pid() from interrupt context while
/// syscall path enables interrupts (sti) before dispatcher. If timer fires
/// while syscall code holds the per-CPU Mutex, the ISR would deadlock trying
/// to acquire the same non-reentrant spinlock on the same CPU.
///
/// Encoding: 0 = no current process, N > 0 = ProcessId N.
/// PID 0 is never assigned, so 0 is a safe sentinel.
static CURRENT_PID: cpu_local::CpuLocal<AtomicUsize> =
    cpu_local::CpuLocal::new(|| AtomicUsize::new(0));

/// Raw pointer to the coverage mutex owned by the task currently executing on
/// each CPU. A fixed array keeps the recorder hot path allocation-free.
#[cfg(feature = "kcov")]
static CURRENT_KCOV_BUFFER: [AtomicPtr<Mutex<coverage::CoverageBuffer>>; cpu_local::MAX_CPUS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; cpu_local::MAX_CPUS];

#[cfg(all(test, feature = "kcov"))]
static KCOV_TASK_PIN_ATTEMPTS: AtomicUsize = AtomicUsize::new(0);

#[cfg(all(test, feature = "kcov"))]
static KCOV_TRY_LOCK_ATTEMPTS: AtomicUsize = AtomicUsize::new(0);

#[cfg(all(test, feature = "kcov"))]
static KCOV_PUBLICATION_PIN_ATTEMPTS: AtomicUsize = AtomicUsize::new(0);

/// Return a task-token slot only after proving that the logical CPU is in the
/// static topology capacity.
#[cfg(feature = "kcov")]
#[inline]
fn current_kcov_slot(cpu_id: usize) -> Option<&'static AtomicPtr<Mutex<coverage::CoverageBuffer>>> {
    CURRENT_KCOV_BUFFER.get(cpu_id)
}

/// M4-1 (force-init): pre-allocate the `CURRENT_PID` per-CPU slab in process context
/// before IRQs are enabled. `current_pid()` is called from the raw timer ISR
/// (arch/interrupts.rs) BEFORE `on_scheduler_tick`; without this the first AP timer IRQ
/// would lazily `Box::new_uninit_slice` the CpuLocal slab while the heap lock may be
/// held, deadlocking in IRQ (the R151-5 class). Call on the BSP before `start_aps()`;
/// the single global `Once` covers every CPU.
pub fn force_init_current_pid() {
    CURRENT_PID.force_init();
}

/// R106-11 (P0-4): Next PID allocation hint for circular scan.
///
/// PID 0 is never allocated; valid PIDs are in [1, PID_MAX].
/// On each allocation, the scan starts from this hint and wraps around.
static NEXT_PID_HINT: Mutex<ProcessId> = Mutex::new(1);

/// R106-1 FIX: 下一个可用的进程 generation（单调递增，永不复用）。
///
/// 每个新进程实例（包括 PID 复用场景）获得唯一的 generation 值，
/// 用于 IPC 授权等需要区分进程身份的场景。u64 空间在实际中不可耗尽。
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// M1-02: global, monotonic per-WAIT sequence allocator for the queue-free
/// `ipc::sync::WaitQueue` timeout path. Unlike the per-queue `wait_generation`
/// (which restarts at 0 for every `WaitQueue` and is therefore NOT unique across
/// queues), this counter is unique across ALL queues and ALL PIDs, so the timer
/// IRQ can identify THE exact pending timed wait by `(pid, seq)` WITHOUT ever
/// dereferencing a `WaitQueue`. That deref of a pointer smuggled through the timer
/// table was a real SMP use-after-free (M1-02): a concurrent `FUTEX_WAKE` +
/// `cleanup_empty_bucket` could free the heap `Arc<WaitQueue>` between the drain's
/// lock-dropped Phase-1 copy and the Phase-2 deref. `0` is the reserved "no active
/// timed wait" sentinel for `Process.active_wait_seq`.
static NEXT_WAIT_SEQ: AtomicU64 = AtomicU64::new(1);

/// M1-02: allocate the next globally-unique wait sequence. Skips the reserved `0`
/// sentinel on the (practically unreachable) u64 wraparound, so an allocated seq
/// can never collide with the born-clean `active_wait_seq` value.
#[inline]
pub fn alloc_wait_seq() -> u64 {
    loop {
        let seq = NEXT_WAIT_SEQ.fetch_add(1, Ordering::Relaxed); // lint-fetch-add: allow (wait sequence counter)
        if seq != 0 {
            return seq;
        }
    }
}

/// 初始化进程子系统
///
/// 必须在任何进程创建或调度之前调用，以确保 BOOT_CR3 捕获正确的引导页表值。
pub fn init() {
    // 强制 BOOT_CR3 lazy_static 初始化，确保捕获当前（引导）CR3
    let (boot_frame, _) = *BOOT_CR3;
    let boot_phys = boot_frame.start_address().as_u64() & !0x0FFF;
    BOOT_CR3_PHYS.store(boot_phys, Ordering::Release);
    mm::register_boot_root(boot_phys);
    mm::heap_admission::register_cache_reclaim_callback(drain_all_recycled_pcbs);
    prepare_kernel_stack_region();
    // N4: Pre-allocate the sentinel MmState once at boot so exiting vfork
    // children detach their shared VM allocation-free at runtime.
    let _ = detached_zombie_mm();
    klog_always!("  Process subsystem initialized (boot CR3 cached)");
}

// ============================================================================
// P9: Bounded Per-CPU Recyclable Process PCB Pool
// ============================================================================

/// Per-CPU slot bound: holds a full 8-child fork/reap wave locally with zero
/// cross-CPU lock contention.
const PCB_RECYCLE_PER_CPU_CAP: usize = 8;
/// System-wide cap on parked recycled PCBs (~160 KiB total across all CPUs),
/// drained immediately on parent exit or `HeapClass` admission pressure.
const PCB_RECYCLE_GLOBAL_CAP: usize = 16;
const PCB_RECYCLE_MAX_NAME_CAP: usize = 64;
const PCB_RECYCLE_MAX_FD_CAP: usize = 32;
const PCB_RECYCLE_MAX_CAP_SLOTS: usize = 32;

struct RecycledPcbEntry {
    process: ProcessArc,
    charger_owner_key: usize,
    child_host_uid: u32,
    name_cap: usize,
}

struct PcbRecycleSlot {
    entries: [Option<RecycledPcbEntry>; PCB_RECYCLE_PER_CPU_CAP],
    len: usize,
}

impl PcbRecycleSlot {
    const fn new() -> Self {
        Self {
            entries: [const { None }; PCB_RECYCLE_PER_CPU_CAP],
            len: 0,
        }
    }
}

#[repr(align(64))]
struct CacheAlignedPcbRecycleSlot {
    lock: Mutex<PcbRecycleSlot>,
    count: AtomicUsize,
}

impl CacheAlignedPcbRecycleSlot {
    const fn new() -> Self {
        Self {
            lock: Mutex::new(PcbRecycleSlot::new()),
            count: AtomicUsize::new(0),
        }
    }
}

static PCB_RECYCLE_POOLS: [CacheAlignedPcbRecycleSlot; 64] =
    [const { CacheAlignedPcbRecycleSlot::new() }; 64];
static PCB_RECYCLE_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn pcb_recycle_cpu_index() -> usize {
    cpu_local::current_cpu_id() % PCB_RECYCLE_POOLS.len()
}

/// Drain every recycled PCB across all CPUs using non-blocking `try_lock()`,
/// dropping detached `ProcessArc`s outside slot locks.
///
/// Registered with `mm::heap_admission::register_cache_reclaim_callback` so
/// parked PCBs never cause a false `HeapClass::CoreProcess` or global-heap
/// admission failure, and also invoked if `PROCESS_ARC_CHARGES` fills.
pub(crate) fn drain_all_recycled_pcbs() -> usize {
    if PCB_RECYCLE_COUNT.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut reclaimed = 0usize;
    let max_slots = cpu_local::max_cpus().min(PCB_RECYCLE_POOLS.len());
    for cpu in 0..max_slots {
        if PCB_RECYCLE_POOLS[cpu].count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut detached: [Option<RecycledPcbEntry>; PCB_RECYCLE_PER_CPU_CAP] =
            [const { None }; PCB_RECYCLE_PER_CPU_CAP];
        let taken = x86_64::instructions::interrupts::without_interrupts(|| {
            let Some(mut slot) = PCB_RECYCLE_POOLS[cpu].lock.try_lock() else {
                return 0;
            };
            let n = slot.len;
            for i in 0..n {
                detached[i] = slot.entries[i].take();
            }
            slot.len = 0;
            PCB_RECYCLE_POOLS[cpu].count.store(0, Ordering::Release);
            if n > 0 {
                PCB_RECYCLE_COUNT.fetch_sub(n, Ordering::AcqRel);
            }
            n
        });
        if taken > 0 {
            reclaimed += taken;
            drop(detached);
        }
    }
    reclaimed
}

/// Drain any recycled PCBs whose `HeapCharge` belongs to an exiting parent's
/// `HeapOwner` (`owner_key`), releasing its retained owner bytes immediately
/// on parent teardown.
fn drain_recycled_pcbs_for_owner(owner_key: usize) {
    if owner_key == 0 || PCB_RECYCLE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let max_slots = cpu_local::max_cpus().min(PCB_RECYCLE_POOLS.len());
    for cpu in 0..max_slots {
        if PCB_RECYCLE_POOLS[cpu].count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let mut detached: [Option<RecycledPcbEntry>; PCB_RECYCLE_PER_CPU_CAP] =
            [const { None }; PCB_RECYCLE_PER_CPU_CAP];
        let taken = x86_64::instructions::interrupts::without_interrupts(|| {
            let mut slot = PCB_RECYCLE_POOLS[cpu].lock.lock();
            let mut dst = 0usize;
            let mut out = 0usize;
            let old_len = slot.len;
            for i in 0..old_len {
                let entry = slot.entries[i].take();
                if let Some(e) = entry {
                    if e.charger_owner_key == owner_key {
                        detached[out] = Some(e);
                        out += 1;
                    } else {
                        slot.entries[dst] = Some(e);
                        dst += 1;
                    }
                }
            }
            slot.len = dst;
            PCB_RECYCLE_POOLS[cpu].count.store(dst, Ordering::Release);
            if out > 0 {
                PCB_RECYCLE_COUNT.fetch_sub(out, Ordering::AcqRel);
            }
            out
        });
        if taken > 0 {
            drop(detached);
        }
    }
}

/// Scrub and park a uniquely owned, fully torn-down child `ProcessArc` into
/// this CPU's bounded recycle slot so the next `fork()` by the same parent
/// skips 8 separate `Arc` allocations/frees and `HeapClass::CoreProcess`
/// admission churn.
fn try_recycle_reaped_pcb(
    mut process: ProcessArc,
    mut fds_to_drop: AdmittedMap<i32, FileDescriptor>,
) {
    // Run every FileOps destructor BEFORE touching any lock or eligibility check.
    fds_to_drop.clear_retaining_capacity();

    if PCB_RECYCLE_COUNT.load(Ordering::Acquire) >= PCB_RECYCLE_GLOBAL_CAP {
        drop(fds_to_drop);
        drop(process);
        return;
    }

    // RF180-40 / Codex P2 fix: use `Arc::get_mut` to atomically prove both
    // `strong_count == 1` and `weak_count == 0` without racing a concurrent
    // `Weak::upgrade()` + `Weak::drop()` interleaving.
    let (eligible, charger_owner_key, child_host_uid, name_cap) = {
        let Some(process_mutex) = Arc::get_mut(&mut process) else {
            drop(fds_to_drop);
            drop(process);
            return;
        };
        let mut proc = process_mutex.lock();
        let owner_key = proc
            ._heap_charge
            .as_ref()
            .map_or(0, mm::HeapCharge::owner_key);
        let child_uid = proc.thread_group.heap_owner.host_uid();
        let basic_ok = owner_key != 0
            && child_uid.is_some()
            && proc.memory_space == 0
            && proc.user_memory_space == 0
            && proc.kernel_stack.as_u64() == 0
            && proc.kernel_stack_phys.is_none()
            && proc.kernel_stack_rcu.is_none()
            && proc.watchdog_handle.is_none()
            && proc._name_heap_charge.is_none()
            && proc._vfork_mm_heap_charge.is_none()
            && proc.exe_path.is_none()
            && proc.vfork_parent.is_none()
            && proc.vfork_waiting_child.is_none()
            && proc.name.capacity() <= PCB_RECYCLE_MAX_NAME_CAP;

        // Atomically prove exclusive ownership (`strong == 1 && weak == 0`) of
        // every sub-Arc via `Arc::get_mut` before mutating or scrubbing state.
        let unique_sub_arcs = basic_ok
            && Arc::get_mut(&mut proc.mm).is_some()
            && Arc::get_mut(&mut proc.cap_table).is_some()
            && Arc::get_mut(&mut proc.thread_group).is_some()
            && Arc::get_mut(&mut proc.files).is_some()
            && Arc::get_mut(&mut proc.sigactions).is_some()
            && Arc::get_mut(&mut proc.fs).is_some()
            && Arc::get_mut(&mut proc.credentials).is_some();

        if !unique_sub_arcs {
            (false, 0, 0, 0)
        } else {
            // Clear owned sub-structures first so any child-owned heap charges
            // are released before verifying `heap_owner` uniqueness and emptiness.
            proc.cap_table
                .clear_for_recycle(owner_key, PCB_RECYCLE_MAX_CAP_SLOTS);
            *proc.mm.lock() = MmState::new(DEFAULT_MMAP_BASE);
            proc.sigactions.reset_for_recycle();
            proc.fs.clear_for_recycle();
            proc.credentials.reset_for_recycle();
            proc.children.clear();
            proc.pid_ns_chain.clear();
            proc.exit_pid_identity = crate::pid_namespace::ExitPidIdentity::empty();
            proc.pi_boosts = crate::fallible_map::FallibleOrderedMap::new();
            proc.pi_boost_reservation = None;
            proc.seccomp_state = SeccompState::new();
            proc.pledge_state = None;
            proc.rt_sigqueue = crate::signal::RtSigQueue::new();
            #[cfg(feature = "kcov")]
            {
                proc.kcov = None;
            }

            let reused_fd_table = if fds_to_drop.capacity() > 0
                && fds_to_drop.capacity() <= PCB_RECYCLE_MAX_FD_CAP
                && fds_to_drop.charge_owner_key() == owner_key
            {
                Some(core::mem::replace(
                    &mut fds_to_drop,
                    AdmittedMap::new(HeapClass::CoreProcess),
                ))
            } else {
                None
            };
            proc.files.reset_for_recycle(reused_fd_table);

            // Atomically verify the child's own `HeapOwner` has no remaining
            // strong/weak references AND zero live charges before recycling.
            let heap_owner_exclusive_empty = Arc::get_mut(&mut proc.thread_group)
                .and_then(|tg| Arc::get_mut(&mut tg.heap_owner))
                .is_some_and(|ho| ho.is_empty());
            if !heap_owner_exclusive_empty {
                (false, 0, 0, 0)
            } else {
                proc.thread_group.reset_for_recycle();
                proc.name.clear();
                // Scrub CPU/FPU register state and rlimits off the fork critical path.
                unsafe {
                    Context::init_in_place(&mut proc.context as *mut Context);
                    init_default_rlimits_in_place(&mut proc.rlimits as *mut _);
                }
                proc.fpu_used = false;
                // Detach non-root namespaces so container namespaces are never pinned.
                proc.pid_ns_for_children = crate::pid_namespace::ROOT_PID_NAMESPACE.clone();
                proc.mount_ns = crate::mount_namespace::ROOT_MNT_NAMESPACE.clone();
                proc.mount_ns_for_children = crate::mount_namespace::ROOT_MNT_NAMESPACE.clone();
                proc.ipc_ns = crate::ipc_namespace::ROOT_IPC_NAMESPACE.clone();
                proc.ipc_ns_for_children = crate::ipc_namespace::ROOT_IPC_NAMESPACE.clone();
                proc.net_ns = crate::net_namespace::ROOT_NET_NAMESPACE.clone();
                proc.net_ns_for_children = crate::net_namespace::ROOT_NET_NAMESPACE.clone();
                proc.user_ns = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
                proc.user_ns_for_children = crate::user_namespace::ROOT_USER_NAMESPACE.clone();
                (true, owner_key, child_uid.unwrap(), proc.name.capacity())
            }
        }
    };

    drop(fds_to_drop);
    if !eligible {
        drop(process);
        return;
    }

    // Reserve one slot in the global cap before locking the local CPU pool.
    if PCB_RECYCLE_COUNT
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
            (c < PCB_RECYCLE_GLOBAL_CAP).then_some(c + 1)
        })
        .is_err()
    {
        drop(process);
        return;
    }

    let entry = RecycledPcbEntry {
        process,
        charger_owner_key,
        child_host_uid,
        name_cap,
    };
    let cpu = pcb_recycle_cpu_index();
    let rejected = x86_64::instructions::interrupts::without_interrupts(|| {
        let Some(mut slot) = PCB_RECYCLE_POOLS[cpu].lock.try_lock() else {
            return Some(entry);
        };
        if slot.len >= PCB_RECYCLE_PER_CPU_CAP {
            return Some(entry);
        }
        let idx = slot.len;
        slot.entries[idx] = Some(entry);
        slot.len = idx + 1;
        PCB_RECYCLE_POOLS[cpu]
            .count
            .store(idx + 1, Ordering::Release);
        None
    });
    if let Some(rejected_entry) = rejected {
        PCB_RECYCLE_COUNT.fetch_sub(1, Ordering::AcqRel);
        drop(rejected_entry);
    }
}

#[inline]
fn try_pop_recycled_entry_from_slot(
    cpu: usize,
    owner_key: usize,
    target_uid: u32,
    needed_name: usize,
) -> Option<RecycledPcbEntry> {
    if PCB_RECYCLE_POOLS[cpu].count.load(Ordering::Acquire) == 0 {
        return None;
    }
    x86_64::instructions::interrupts::without_interrupts(|| {
        let Some(mut slot) = PCB_RECYCLE_POOLS[cpu].lock.try_lock() else {
            return None;
        };
        let mut found_idx = None;
        for i in (0..slot.len).rev() {
            if let Some(e) = slot.entries[i].as_ref() {
                if e.charger_owner_key == owner_key
                    && e.child_host_uid == target_uid
                    && e.name_cap >= needed_name
                {
                    found_idx = Some(i);
                    break;
                }
            }
        }
        let idx = found_idx?;
        let entry = slot.entries[idx].take();
        let last = slot.len - 1;
        if idx != last {
            slot.entries[idx] = slot.entries[last].take();
        }
        slot.len = last;
        PCB_RECYCLE_POOLS[cpu].count.store(last, Ordering::Release);
        PCB_RECYCLE_COUNT.fetch_sub(1, Ordering::AcqRel);
        entry
    })
}

/// Try to pop and reinitialize a scrubbed recycled `ProcessArc` from this CPU's
/// local recycle slot (falling back to non-blocking cross-CPU steal when the
/// parent migrated across CPUs between `waitpid` and `fork`), matching the
/// caller's exact `HeapOwner`, `host_uid`, and `name` buffer capacity.
fn try_pop_recycled_pcb_for_fork(
    pid: ProcessId,
    ppid: ProcessId,
    name: &ProcessNameSnapshot,
    priority: Priority,
) -> Option<ProcessArc> {
    if PCB_RECYCLE_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let owner_key = mm::heap_admission::current_owner_key();
    if owner_key == 0 {
        return None;
    }
    let target_uid = mm::heap_admission::current_host_uid().unwrap_or(65534);
    let needed_name = name.as_str().len();

    let local_cpu = pcb_recycle_cpu_index();
    let mut popped =
        try_pop_recycled_entry_from_slot(local_cpu, owner_key, target_uid, needed_name);
    if popped.is_none() && PCB_RECYCLE_COUNT.load(Ordering::Acquire) > 0 {
        let max_slots = cpu_local::max_cpus().min(PCB_RECYCLE_POOLS.len());
        for offset in 1..max_slots {
            let cpu = (local_cpu + offset) % max_slots;
            if let Some(stolen) =
                try_pop_recycled_entry_from_slot(cpu, owner_key, target_uid, needed_name)
            {
                popped = Some(stolen);
                break;
            }
        }
    }
    let popped = popped?;

    let process = popped.process;
    {
        let mut proc = process.lock();
        // Compile-time exhaustiveness guard matching `init_with_allocations_in_place`:
        // fails to compile if any field is added to `Process` without being handled here.
        let _exhaustiveness_guard = |p: &Process| {
            let Process {
                pid: _,
                generation: _,
                tid: _,
                tgid: _,
                ns_tgid: _,
                ppid: _,
                is_thread: _,
                name: _,
                exe_path: _,
                state: _,
                stopped: _,
                pending_signals: _,
                blocked: _,
                sigactions: _,
                saved_blocked: _,
                saved_frame_ptr: _,
                saved_frame_owner: _,
                in_signal_handler: _,
                poll_restore_blocked: _,
                sigaltstack: _,
                rt_sigqueue: _,
                tracer_pid: _,
                tracer_generation: _,
                ptrace_privileged_attach: _,
                ptrace_options: _,
                ptrace_seized: _,
                ptrace_syscall_stop: _,
                ptrace_single_step: _,
                ptrace_forced_tf: _,
                ptrace_request_stop_sig: _,
                ptrace_stop_event_code: _,
                ptrace_orig_rax: _,
                ptrace_syscall_orig_valid: _,
                ptrace_restart_deadline: _,
                ptrace_in_group_stop: _,
                ptrace_in_signal_stop: _,
                ptrace_listening: _,
                ptrace_interrupt_pending: _,
                ptrace_group_stop_sig: _,
                ptrace_eventmsg: _,
                ptrace_stop_sig: _,
                ptrace_stopped: _,
                ptrace_stop_pending: _,
                ptrace_stop_seq: _,
                ptrace_irq_rip_rflags: _,
                ptrace_siginfo: _,
                ptrace_siginfo_valid: _,
                ptrace_siginfo_uid_pending: _,
                ptrace_disarm_tf: _,
                ptrace_exit_tracer: _,
                ptrace_exit_pending_reap: _,
                exit_uid: _,
                ptrace_injected_sig: _,
                ptrace_injected_siginfo: _,
                ptrace_deferred_sig: _,
                ptrace_interrupt_restart: _,
                term_sig: _,
                ptrace_attached_count: _,
                ptrace_exit_reports: _,
                priority: _,
                dynamic_priority: _,
                base_dynamic_priority: _,
                pi_boosts: _,
                pi_boost_reservation: _,
                waiting_on_futex: _,
                time_slice: _,
                context: _,
                fpu_used: _,
                kernel_stack: _,
                kernel_stack_top: _,
                kernel_stack_phys: _,
                kernel_stack_rcu: _,
                user_stack: _,
                memory_space: _,
                user_memory_space: _,
                mm: _,
                files: _,
                files_released: _,
                rlimits: _,
                cap_table: _,
                exit_code: _,
                thread_group: _,
                group_fatal: _,
                group_live: _,
                wait_claimed: _,
                exec_handoff: _,
                group_claimed: _,
                shared_chosen: _,
                pending_kill: _,
                pending_exit_code: _,
                waiting_child: _,
                vfork_parent: _,
                vfork_waiting_child: _,
                children: _,
                children_reserved: _,
                children_incomplete: _,
                cpu_time: _,
                wait_ticks: _,
                wait_age_tick: _,
                allowed_cpus: _,
                cpuset_id: _,
                created_at: _,
                credentials: _,
                fs: _,
                nice: _,
                sched_policy: _,
                sched_rt_priority: _,
                sched_reset_on_fork: _,
                sched_runtime: _,
                sched_deadline: _,
                sched_period: _,
                sched_util_min: _,
                sched_util_max: _,
                oom_score_adj: _,
                fs_base: _,
                gs_base: _,
                clear_child_tid: _,
                set_child_tid: _,
                robust_list_head: _,
                robust_list_len: _,
                rseq_addr: _,
                rseq_len: _,
                rseq_sig: _,
                rseq_last_cpu: _,
                pid_ns_chain: _,
                exit_pid_identity: _,
                pid_ns_for_children: _,
                mount_ns: _,
                mount_ns_for_children: _,
                ipc_ns: _,
                ipc_ns_for_children: _,
                net_ns: _,
                net_ns_for_children: _,
                user_ns: _,
                user_ns_for_children: _,
                cgroup_id: _,
                exec_in_progress: _,
                procfs_unpublished: _,
                cpu_quota_debt_ns: _,
                cpu_quota_debt_cgid: _,
                seccomp_state: _,
                pledge_state: _,
                seccomp_installing: _,
                has_seccomp_or_pledge: _,
                spec_ctrl_flags: _,
                seccomp_generation: _,
                watchdog_handle: _,
                teardown_claimed: _,
                teardown_done: _,
                socket_timeout_marker: _,
                wq_timeout_marker: _,
                active_wait_seq: _,
                on_cpu: _,
                switch_reap_pending: _,
                #[cfg(feature = "kcov")]
                    kcov: _,
                _name_heap_charge: _,
                _vfork_mm_heap_charge: _,
                _heap_charge: _,
            } = p;
        };

        proc.pid = pid;
        proc.generation = NEXT_GENERATION.fetch_add(1, Ordering::SeqCst); // lint-fetch-add: allow (generation counter)
        proc.tid = pid;
        proc.tgid = pid;
        proc.ns_tgid = 0;
        proc.ppid = ppid;
        proc.is_thread = false;
        proc.name.clear();
        proc.name.push_str(name.as_str());
        proc.exe_path = None;
        proc.state = ProcessState::Ready;
        proc.stopped = false;
        proc.pending_signals = PendingSignals::new();
        proc.blocked = 0;
        // sigactions already reset on park
        proc.saved_blocked = 0;
        proc.saved_frame_ptr = 0;
        proc.saved_frame_owner = 0;
        proc.in_signal_handler = false;
        proc.poll_restore_blocked = None;
        proc.sigaltstack = crate::signal::SigAltStack::disabled();
        // rt_sigqueue already reset on park
        proc.tracer_pid = None;
        proc.tracer_generation = 0;
        proc.ptrace_privileged_attach = false;
        proc.ptrace_options = 0;
        proc.ptrace_seized = false;
        proc.ptrace_syscall_stop = false;
        proc.ptrace_single_step = false;
        proc.ptrace_forced_tf = false;
        proc.ptrace_request_stop_sig = 0;
        proc.ptrace_stop_event_code = 0;
        proc.ptrace_orig_rax = 0;
        proc.ptrace_syscall_orig_valid = false;
        if proc.ptrace_restart_deadline.take().is_some() {
            dec_active_ptrace_restart_deadlines();
        }
        proc.ptrace_in_group_stop = false;
        proc.ptrace_in_signal_stop = false;
        proc.ptrace_listening = false;
        proc.ptrace_interrupt_pending = false;
        proc.ptrace_group_stop_sig = 0;
        proc.ptrace_eventmsg = 0;
        proc.ptrace_stop_sig = 0;
        proc.ptrace_stopped = false;
        proc.ptrace_stop_pending = false;
        proc.ptrace_stop_seq = 0;
        proc.ptrace_irq_rip_rflags.clear();
        proc.ptrace_siginfo = [0u8; 128];
        proc.ptrace_siginfo_valid = false;
        proc.ptrace_siginfo_uid_pending = false;
        proc.ptrace_disarm_tf = false;
        proc.ptrace_exit_tracer = None;
        proc.ptrace_exit_pending_reap = false;
        proc.exit_uid = 0;
        proc.ptrace_injected_sig = None;
        proc.ptrace_injected_siginfo = None;
        proc.ptrace_deferred_sig = None;
        proc.ptrace_interrupt_restart = false;
        proc.term_sig = 0;
        proc.ptrace_attached_count = 0;
        proc.ptrace_exit_reports.clear();
        proc.priority = priority;
        proc.dynamic_priority = priority;
        proc.base_dynamic_priority = priority;
        // pi_boosts / pi_boost_reservation already reset on park
        proc.waiting_on_futex = None;
        proc.time_slice = calculate_time_slice(priority);
        // context & fpu_used & rlimits already scrubbed/initialized on park
        proc.kernel_stack = VirtAddr::new(0);
        proc.kernel_stack_top = VirtAddr::new(0);
        proc.kernel_stack_phys = None;
        proc.kernel_stack_rcu = None;
        proc.user_stack = None;
        proc.memory_space = 0;
        proc.user_memory_space = 0;
        // mm, files, cap_table, fs, credentials already reset on park
        proc.files_released = false;
        proc.exit_code = None;
        proc.thread_group.init_job_control(pid);
        proc.group_fatal = false;
        proc.group_live = true;
        proc.wait_claimed.store(false, Ordering::Release);
        proc.exec_handoff = None;
        proc.group_claimed = 0;
        proc.shared_chosen = 0;
        proc.pending_kill.store(false, Ordering::Release);
        proc.pending_exit_code.store(0, Ordering::Release);
        proc.waiting_child = None;
        proc.vfork_parent = None;
        proc.vfork_waiting_child = None;
        // children already cleared on park
        proc.children_reserved = 0;
        proc.children_incomplete = false;
        proc.cpu_time = 0;
        proc.cpu_quota_debt_ns = 0;
        proc.cpu_quota_debt_cgid = 0;
        proc.wait_ticks = 0;
        proc.wait_age_tick = crate::get_ticks();
        proc.allowed_cpus = 0xFFFFFFFFFFFFFFFF;
        proc.cpuset_id = 0;
        proc.created_at = time::current_timestamp_ms();
        proc.nice = 0;
        proc.sched_policy = 0;
        proc.sched_rt_priority = 0;
        proc.sched_reset_on_fork = false;
        proc.sched_runtime = 0;
        proc.sched_deadline = 0;
        proc.sched_period = 0;
        proc.sched_util_min = 0;
        proc.sched_util_max = 1024;
        proc.oom_score_adj = 0;
        proc.fs_base = 0;
        proc.gs_base = 0;
        proc.clear_child_tid = 0;
        proc.set_child_tid = 0;
        proc.robust_list_head = 0;
        proc.robust_list_len = 0;
        proc.rseq_addr = 0;
        proc.rseq_len = 0;
        proc.rseq_sig = 0;
        proc.rseq_last_cpu = u32::MAX;
        // pid_ns_chain, exit_pid_identity, namespaces already reset on park
        proc.cgroup_id = 0;
        proc.exec_in_progress = false;
        proc.procfs_unpublished = false;
        // seccomp_state, pledge_state already reset on park
        proc.seccomp_installing = false;
        proc.has_seccomp_or_pledge.store(false, Ordering::Release);
        proc.spec_ctrl_flags.store(0, Ordering::Release);
        proc.seccomp_generation = 0;
        proc.watchdog_handle = None;
        proc.teardown_claimed.store(false, Ordering::Release);
        proc.teardown_done.store(false, Ordering::Release);
        proc.socket_timeout_marker.store(0, Ordering::Release);
        proc.wq_timeout_marker.store(0, Ordering::Release);
        proc.active_wait_seq.store(0, Ordering::Release);
        proc.on_cpu.store(false, Ordering::Release);
        proc.switch_reap_pending.store(false, Ordering::Release);
    }
    Some(process)
}

/// LEAD-KSTACK-WINDOW-1: create the kernel-stack region's page directories
/// before any process, kernel stack or KPTI user root exists.
///
/// A user root's entry island copies PDPT[KPTI island..=511] by value when it
/// is built. A stack mapped later under a PDPT entry that had no directory yet
/// would be missing from older user roots, including the one a new thread
/// shares with its group, and its first interrupt from ring 3 would fault
/// pushing the frame. Boot fails closed if the directories cannot be made.
fn prepare_kernel_stack_region() {
    let mut frame_alloc = FrameAllocator::new();
    // SAFETY: boot root, before any user root; no other CPU edits page tables yet.
    let created = unsafe { mm::page_table::ensure_kernel_stack_directories(&mut frame_alloc) };
    if let Err(error) = created {
        panic!("kernel-stack region page directories: {:?}", error);
    }
}

/// GAP-6 pressure soak: PIDs are reused within this window before the
/// allocator reaches for a higher one. `PROCESS_TABLE` is indexed by PID, so
/// a forward-only scan to `PID_MAX` made its size follow cumulative forks: each
/// new highest PID reallocated the whole table, and after about 10,000 forks
/// that contiguous allocation failed on the fragmented kernel heap (fork
/// `ENOMEM` in the stress-v2 cpu/smp profiles). With the window the table
/// follows the peak live population, and a PID is still not reused until at
/// least this many newer PIDs were handed out.
const PID_REUSE_WINDOW: ProcessId = 4096;

/// Pick a free PID: first inside the reuse window `[1, window)`, starting at
/// `start` and wrapping within the window; then, when the window is full or
/// `extend` is set, anywhere in `[1, pid_max]`.
fn pick_global_pid(
    start: ProcessId,
    window: ProcessId,
    pid_max: ProcessId,
    extend: bool,
    is_free: impl Fn(ProcessId) -> bool,
) -> Option<ProcessId> {
    let window = window.clamp(2, pid_max + 1);
    if !extend {
        let first = if (1..window).contains(&start) {
            start
        } else {
            1
        };
        if let Some(pid) = (first..window).chain(1..first).find(|&pid| is_free(pid)) {
            return Some(pid);
        }
    }
    let first = start.clamp(1, pid_max);
    (first..=pid_max).chain(1..first).find(|&pid| is_free(pid))
}

/// R106-11 (P0-4): Allocate a free global PID with recycling.
///
/// Scans from `hint`, first inside the reuse window and then, when the window
/// is full or `extend` is set, the whole PID range, wrapping to PID 1 (see
/// `pick_global_pid`). PID 0 is never allocated.
///
/// # Lock ordering
///
/// The caller must hold `NEXT_PID_HINT` and pass the already-locked
/// `PROCESS_TABLE` to avoid double-locking.
fn allocate_global_pid(
    hint: &mut ProcessId,
    table: &[Option<ProcessArc>],
    table_capacity: usize,
    extend: bool,
) -> Result<ProcessId, ProcessCreateError> {
    let pid_max = PID_MAX.min(MAX_PID);
    // Lock order: NEXT_PID_HINT -> PROCESS_TABLE -> REAPING_PID_BITS.
    // cleanup_zombie marks under PROCESS_TABLE before releasing the empty slot,
    // so the allocator can never observe a reusable gap between those states.
    let reaping = REAPING_PID_STATE.lock();

    let start = match *hint {
        0 => 1,
        n if n > pid_max => 1,
        n => n,
    };
    // PIDs below the table's current capacity cost no growth.
    let window = PID_REUSE_WINDOW.max(table_capacity);
    let is_free = |pid: ProcessId| {
        table.get(pid).map(|slot| slot.is_none()).unwrap_or(true)
            && !reaping_pid_is_set(&reaping, pid)
            && !crate::rcu::is_stack_callback_pending(pid)
    };
    let pid = pick_global_pid(start, window, pid_max, extend, is_free)
        .ok_or(ProcessCreateError::PidExhausted)?;
    *hint = if pid == pid_max { 1 } else { pid + 1 };
    Ok(pid)
}

/// R158-4 FIX: Reserve a child slot in the parent's children Vec BEFORE allocating
/// any resources. Uses a reservation counter to prevent concurrent capacity theft.
/// Returns Ok(()) on success or if ppid == 0 (kernel threads have no parent).
pub fn reserve_child_slot(ppid: ProcessId) -> Result<(), ProcessCreateError> {
    if ppid == 0 {
        return Ok(());
    }
    let table = PROCESS_TABLE.lock();
    if let Some(Some(parent_arc)) = table.get(ppid) {
        let mut parent = parent_arc.lock();
        let needed_capacity = parent.children.len() + parent.children_reserved + 1;
        let current_capacity = parent.children.capacity();
        if current_capacity < needed_capacity {
            let additional = needed_capacity - current_capacity;
            parent
                .children
                .try_reserve(additional)
                .map_err(|_| ProcessCreateError::OutOfMemory)?;
        }
        parent.children_reserved += 1;
        Ok(())
    } else {
        Ok(())
    }
}

/// R158-4 FIX: Commit a previously reserved child slot — push is infallible
/// because capacity was pre-reserved.
pub fn commit_child_slot(ppid: ProcessId, child_pid: ProcessId) {
    if ppid == 0 {
        return;
    }
    let table = PROCESS_TABLE.lock();
    if let Some(Some(parent_arc)) = table.get(ppid) {
        let mut parent = parent_arc.lock();
        if parent.children_reserved > 0 {
            parent.children_reserved -= 1;
        }
        parent
            .children
            .push_reserved(child_pid)
            .expect("reserved parent child slot disappeared");
    }
}

/// R158-4 FIX: Cancel a child-slot reservation on any error path before commit.
pub fn cancel_child_slot(ppid: ProcessId) {
    if ppid == 0 {
        return;
    }
    let table = PROCESS_TABLE.lock();
    if let Some(Some(parent_arc)) = table.get(ppid) {
        let mut parent = parent_arc.lock();
        if parent.children_reserved > 0 {
            parent.children_reserved -= 1;
        }
    }
}

/// RAII guard that cancels a child-slot reservation on Drop unless committed.
struct ChildSlotGuard {
    ppid: ProcessId,
    committed: bool,
}

impl ChildSlotGuard {
    fn new(ppid: ProcessId) -> Self {
        Self {
            ppid,
            committed: false,
        }
    }
    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for ChildSlotGuard {
    fn drop(&mut self) {
        if !self.committed {
            cancel_child_slot(self.ppid);
        }
    }
}

enum ProcessTablePublicationAttempt {
    NeedCapacity,
    Complete(Result<(), ProcessCreateError>),
}

/// RF180-43: publish a fully prepared PCB while every source PID namespace is
/// live without allocating or deallocating under namespace/PROCESS_TABLE locks.
/// A capacity miss exits the lifecycle lock set, prepares detached admitted
/// backing, and retries; shutdown is revalidated on every commit attempt.
fn publish_process_with_pid_sources(
    sources: &crate::pid_namespace::PidPublicationSources,
    process: &ProcessArc,
    pid: ProcessId,
    ppid: ProcessId,
    slot_guard: &mut ChildSlotGuard,
) -> Result<(), ProcessCreateError> {
    let target_capacity = pid.checked_add(1).ok_or(ProcessCreateError::PidExhausted)?;
    let mut prepared: Option<PreparedAdmittedVecCapacity<Option<ProcessArc>>> = None;

    loop {
        let mut retired: Option<RetiredAdmittedVecCapacity<Option<ProcessArc>>> = None;
        let attempt = sources
            .with_live_publication(|| {
                let mut table = PROCESS_TABLE.lock();
                if table.len() <= pid && table.capacity() < target_capacity {
                    let Some(candidate) = prepared.take() else {
                        return ProcessTablePublicationAttempt::NeedCapacity;
                    };
                    assert!(candidate.capacity() >= target_capacity);
                    retired = Some(
                        table
                            .install_prepared_deferred(candidate)
                            .expect("validated process-table backing rejected"),
                    );
                }

                while table.len() <= pid {
                    if table.push_reserved(None).is_err() {
                        return ProcessTablePublicationAttempt::Complete(Err(
                            ProcessCreateError::OutOfMemory,
                        ));
                    }
                }
                if table[pid].is_some() {
                    return ProcessTablePublicationAttempt::Complete(Err(
                        ProcessCreateError::PidExhausted,
                    ));
                }

                table[pid] = Some(process.clone());
                note_process_table_insert_locked();
                if ppid > 0 {
                    if let Some(Some(parent_arc)) = table.get(ppid) {
                        let mut parent = parent_arc.lock();
                        if parent.children_reserved > 0 {
                            parent.children_reserved -= 1;
                        }
                        parent
                            .children
                            .push_reserved(pid)
                            .expect("reserved parent child slot disappeared");
                    }
                }
                slot_guard.commit();
                ProcessTablePublicationAttempt::Complete(Ok(()))
            })
            .map_err(|_| ProcessCreateError::NamespaceError)?;

        drop(retired);
        match attempt {
            ProcessTablePublicationAttempt::Complete(result) => {
                drop(prepared);
                return result;
            }
            ProcessTablePublicationAttempt::NeedCapacity => {
                drop(prepared.take());
                // GAP-6: grow geometrically. Growing to exactly `pid + 1`
                // reallocated and copied the whole table for every new
                // highest PID.
                let grown = target_capacity
                    .checked_next_power_of_two()
                    .unwrap_or(target_capacity)
                    .min(PID_MAX + 1)
                    .max(target_capacity);
                prepared = Some(
                    PreparedAdmittedVecCapacity::try_new(HeapClass::CoreProcess, grown)
                        .map_err(|_| ProcessCreateError::OutOfMemory)?,
                );
            }
        }
    }
}

/// RF180-16: allocation-free rollback for a process whose namespace mappings
/// exist but whose PCB was never published in PROCESS_TABLE. The PID chain is
/// moved out so OOM/shutdown rejection cannot recurse into allocation while
/// returning namespace slots and the kernel stack.
fn cleanup_unpublished_process_resources(
    process: &ProcessArc,
    pid: ProcessId,
    stack_base: VirtAddr,
    stack_phys: PhysFrame<Size4KiB>,
) {
    let (chain, permit) = {
        let mut proc = process.lock();
        (
            core::mem::replace(
                &mut proc.pid_ns_chain,
                AdmittedVec::new(HeapClass::CoreProcess),
            ),
            proc.kernel_stack_rcu
                .take()
                .expect("kernel stack missing RCU reclaim permit"),
        )
    };
    if !chain.is_empty() {
        crate::pid_namespace::detach_pid_chain(&chain, pid);
    }
    free_kernel_stack(pid, stack_base, stack_phys, permit);
}

/// 创建新进程
///
/// # Arguments
/// * `name` - 进程名称
/// * `ppid` - 父进程 ID（0 表示无父进程）
/// * `priority` - 进程优先级
///
/// # Returns
/// 成功返回新创建进程的 PID，失败返回错误
///
/// # Security Fix Z-7
/// 内核栈分配失败时必须返回错误终止进程创建，绝不能共享内核栈
pub fn create_process<N: IntoProcessNameSnapshot>(
    name: N,
    ppid: ProcessId,
    priority: Priority,
) -> Result<ProcessId, ProcessCreateError> {
    create_process_arc(name, ppid, priority).map(|(pid, _)| pid)
}

/// Internal counterpart to [`create_process`] that also returns the published
/// `ProcessArc` so `sys_fork` avoids an extra `PROCESS_TABLE` lookup.
pub(crate) fn create_process_arc<N: IntoProcessNameSnapshot>(
    name: N,
    ppid: ProcessId,
    priority: Priority,
) -> Result<(ProcessId, ProcessArc), ProcessCreateError> {
    create_process_arc_inner(name, ppid, priority, None, None, false)
}

/// N4: Counterpart to [`create_process`] for `sys_clone` that marks the child
/// `procfs_unpublished = true` BEFORE `PROCESS_TABLE` insertion so procfs hides
/// the PID until inherited credentials and `exe_path` are installed and
/// `publish_ready_at()` commits it.
pub(crate) fn create_process_for_clone<N: IntoProcessNameSnapshot>(
    name: N,
    ppid: ProcessId,
    priority: Priority,
) -> Result<ProcessId, ProcessCreateError> {
    create_process_arc_inner(name, ppid, priority, None, None, true).map(|(pid, _)| pid)
}

/// Fast path for `sys_fork_with_parent` which already holds `parent_process`
/// and snapshotted `(pid_ns_for_children, mount_ns_for_children)`, avoiding two
/// redundant `PROCESS_TABLE` + parent PCB lock acquisitions.
pub(crate) fn create_process_arc_for_fork<N: IntoProcessNameSnapshot>(
    name: N,
    ppid: ProcessId,
    priority: Priority,
    parent_process: &ProcessArc,
    parent_ns: (
        crate::pid_namespace::PidNamespaceArc,
        Arc<crate::mount_namespace::MountNamespace>,
    ),
) -> Result<(ProcessId, ProcessArc), ProcessCreateError> {
    create_process_arc_inner(
        name,
        ppid,
        priority,
        Some(parent_process),
        Some(parent_ns),
        true,
    )
}

fn create_process_arc_inner<N: IntoProcessNameSnapshot>(
    name: N,
    ppid: ProcessId,
    priority: Priority,
    parent_process: Option<&ProcessArc>,
    parent_ns: Option<(
        crate::pid_namespace::PidNamespaceArc,
        Arc<crate::mount_namespace::MountNamespace>,
    )>,
    procfs_unpublished: bool,
) -> Result<(ProcessId, ProcessArc), ProcessCreateError> {
    let name = name.into_process_name_snapshot();
    // R158-4 FIX: Reserve parent child slot BEFORE allocating any resources.
    // If reservation fails, return ENOMEM with no cleanup needed.
    if let Some(parent_arc) = parent_process {
        let mut parent = parent_arc.lock();
        let needed_capacity = parent.children.len() + parent.children_reserved + 1;
        let current_capacity = parent.children.capacity();
        if current_capacity < needed_capacity {
            let additional = needed_capacity - current_capacity;
            parent
                .children
                .try_reserve(additional)
                .map_err(|_| ProcessCreateError::OutOfMemory)?;
        }
        parent.children_reserved += 1;
    } else {
        reserve_child_slot(ppid)?;
    }
    let mut slot_guard = ChildSlotGuard::new(ppid);

    // R106-11 (P0-4): Allocate PID via recycling scan.
    // Lock ordering: NEXT_PID_HINT → PROCESS_TABLE (consistent with all paths).
    //
    // Kernel stack deallocation is deferred via call_rcu(), so a recycled PID's
    // stack slot may still be mapped. If allocate_kernel_stack returns AlreadyMapped,
    // advance the hint past that PID and retry with the next candidate.
    let mut hint_guard = NEXT_PID_HINT.lock();

    // A PID may be free in PROCESS_TABLE while its old stack callback is still
    // queued. Scan the complete bounded PID space so one busy recycled PID (or
    // even a large teardown wave) never becomes a false global admission failure.
    const MAX_STACK_RETRIES: usize = PID_MAX;
    let mut stack_retries = 0;
    let mut flushed_pending_stacks = false;
    let (pid, stack_base, stack_top, stack_phys, stack_rcu) = loop {
        let pid = {
            let table = PROCESS_TABLE.read();
            // GAP-6: leave the reuse window only after a window's worth of
            // candidates were busy with deferred stack reclamation.
            let extend = stack_retries >= PID_REUSE_WINDOW;
            allocate_global_pid(&mut hint_guard, &table, table.capacity(), extend)?
        };

        match allocate_kernel_stack(pid) {
            Ok((base, top, phys, permit)) => break (pid, base, top, phys, permit),
            Err(KernelStackError::AlreadyMapped | KernelStackError::ReclaimPending) => {
                // Stack slot still mapped from RCU-deferred free; skip this PID.
                stack_retries += 1;
                if stack_retries >= MAX_STACK_RETRIES {
                    kprintln!(
                        "Error: all {} PID stack slots are still mapped or reclaim-pending",
                        stack_retries
                    );
                    return Err(ProcessCreateError::KernelStackAllocFailed(
                        KernelStackError::AlreadyMapped,
                    ));
                }
                // Advance hint past the stale PID so the next scan starts beyond it.
                // The slot is None in PROCESS_TABLE, so the allocator will normally
                // return it again on wrap-around. However, with forward-scanning and
                // a large PID space (32768), the RCU grace period will almost certainly
                // complete before the allocator wraps back to this PID.
                let pid_max = PID_MAX.min(MAX_PID);
                *hint_guard = if pid >= pid_max { 1 } else { pid + 1 };
                continue;
            }
            Err(KernelStackError::AllocationFailed)
                if !flushed_pending_stacks
                    && (crate::kstack_flush::stats().pending > 0
                        || crate::kstack_flush::cached_frame_count() > 0)
                    && x86_64::instructions::interrupts::are_enabled() =>
            {
                // Under memory pressure, reclaim frames held in the batched
                // kernel-stack TLB flush queue before failing process creation.
                // Drop `NEXT_PID_HINT` before invoking the cross-CPU flush.
                flushed_pending_stacks = true;
                drop(hint_guard);
                crate::kstack_flush::complete_now();
                hint_guard = NEXT_PID_HINT.lock();
                continue;
            }
            Err(e) => {
                kprintln!(
                    "Error: Failed to allocate kernel stack for PID {}: {:?}",
                    pid,
                    e
                );
                return Err(ProcessCreateError::KernelStackAllocFailed(e));
            }
        }
    };

    let process = if ppid != 0 {
        if let Some(recycled) = try_pop_recycled_pcb_for_fork(pid, ppid, &name, priority) {
            recycled
        } else {
            match Process::try_new_pcb_inner(pid, ppid, name, priority, false) {
                Ok(process) => process,
                Err(error) => {
                    free_kernel_stack(pid, stack_base, stack_phys, stack_rcu);
                    return Err(error);
                }
            }
        }
    } else {
        match Process::try_new_pcb_inner(pid, ppid, name, priority, true) {
            Ok(process) => process,
            Err(error) => {
                free_kernel_stack(pid, stack_base, stack_phys, stack_rcu);
                return Err(error);
            }
        }
    };
    if ppid == 0 {
        let result = process.lock().initialize_standard_fds();
        if let Err(error) = result {
            free_kernel_stack(pid, stack_base, stack_phys, stack_rcu);
            return Err(error);
        }
    }

    // F.1 PID Namespace & Mount Namespace: inherit from caller snapshot when provided
    // (`fork` fast path) or in ONE PROCESS_TABLE + parent PCB lock acquisition.
    let (target_ns, target_mnt_ns) = if let Some(ns) = parent_ns {
        ns
    } else if ppid == 0 {
        (
            crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
            crate::mount_namespace::ROOT_MNT_NAMESPACE.clone(),
        )
    } else {
        let table = PROCESS_TABLE.lock();
        if let Some(Some(parent)) = table.get(ppid) {
            let p = parent.lock();
            (
                p.pid_ns_for_children.clone(),
                p.mount_ns_for_children.clone(),
            )
        } else {
            (
                crate::pid_namespace::ROOT_PID_NAMESPACE.clone(),
                crate::mount_namespace::ROOT_MNT_NAMESPACE.clone(),
            )
        }
    };

    // Assign PID chain and populate kernel stack + namespaces + root creds in ONE PCB lock.
    let pid_publication_sources =
        match crate::pid_namespace::assign_pid_chain(target_ns.clone(), pid) {
            Ok(chain) => {
                let Some(publication_sources) =
                    crate::pid_namespace::PidPublicationSources::from_chain(&chain)
                else {
                    let mut proc = process.lock();
                    proc.kernel_stack = stack_base;
                    proc.kernel_stack_top = stack_top;
                    proc.kernel_stack_phys = Some(stack_phys);
                    proc.kernel_stack_rcu = Some(stack_rcu);
                    proc.pid_ns_chain = chain;
                    drop(proc);
                    cleanup_unpublished_process_resources(&process, pid, stack_base, stack_phys);
                    return Err(ProcessCreateError::NamespaceError);
                };
                let mut proc = process.lock();
                proc.kernel_stack = stack_base;
                proc.kernel_stack_top = stack_top;
                proc.kernel_stack_phys = Some(stack_phys);
                proc.kernel_stack_rcu = Some(stack_rcu);
                if ppid == 0 {
                    proc.credentials
                        .replace_unpublished(Credentials::with_ids(0, 0, 0, 0));
                }
                proc.pid_ns_chain = chain;
                proc.pid_ns_for_children = target_ns;
                proc.mount_ns = target_mnt_ns.clone();
                bump_fs_ctx_mutation_seq();
                proc.mount_ns_for_children = target_mnt_ns;
                proc.procfs_unpublished = procfs_unpublished;
                publication_sources
            }
            Err(e) => {
                kprintln!("Error: Failed to assign PID namespace chain: {:?}", e);
                let _ = e;
                let mut proc = process.lock();
                proc.kernel_stack = stack_base;
                proc.kernel_stack_top = stack_top;
                proc.kernel_stack_phys = Some(stack_phys);
                proc.kernel_stack_rcu = Some(stack_rcu);
                drop(proc);
                cleanup_unpublished_process_resources(&process, pid, stack_base, stack_phys);
                return Err(ProcessCreateError::NamespaceError);
            }
        };

    // RF180-16: namespace mapping and PCB publication are one lifecycle
    // transaction. Lock order is namespace sources (root->leaf) ->
    // PROCESS_TABLE -> parent PCB. Init teardown takes only one source lock,
    // releases it before PROCESS_TABLE lookup, and therefore cannot deadlock:
    // publication-first is enumerated; shutdown-first rejects publication.
    if let Err(error) = publish_process_with_pid_sources(
        &pid_publication_sources,
        &process,
        pid,
        ppid,
        &mut slot_guard,
    ) {
        cleanup_unpublished_process_resources(&process, pid, stack_base, stack_phys);
        return Err(error);
    }

    // Safe to release now — the PID slot is occupied in PROCESS_TABLE
    drop(hint_guard);

    // E.5 Cpuset: count kernel-created tasks (ppid == 0) so root cpuset reflects live tasks.
    // Fork path handles task counting separately via fork.rs which also copies cpuset_id.
    if ppid == 0 {
        let cpuset_id = process.lock().cpuset_id;
        notify_cpuset_task_joined(cpuset_id);
    }

    // G.1 Observability: Register watchdog for hung-task detection.
    // Best-effort registration - failure is logged but doesn't fail process creation.
    // The 10-second timeout catches true hangs while allowing normal blocking operations.
    let now_ms = time::current_timestamp_ms();
    let cfg = WatchdogConfig {
        task_id: pid as u64,
        timeout_ms: WATCHDOG_TIMEOUT_MS,
    };
    match register_watchdog(cfg, now_ms) {
        Ok(handle) => {
            process.lock().watchdog_handle = Some(handle);
        }
        Err(_) => {
            // Watchdog slots full - system under heavy load but not fatal
            // R104-2 FIX: Gate diagnostic println behind debug_assertions.
            kprintln!(
                "  Warning: Failed to register watchdog for PID {} (slots full)",
                pid
            );
        }
    }

    // R104-2 FIX: Gate diagnostic println behind debug_assertions and avoid
    // locking the published PCB when Info logging is disabled.
    if klog::enabled(klog::Level::Info) {
        let proc = process.lock();
        klog!(
            Info,
            "Created process: PID={}, Name={}, Priority={}",
            pid,
            proc.name,
            priority
        );
    }

    Ok((pid, process))
}

/// F.1 PID Namespace: Create a process in a specific namespace.
///
/// This is used by sys_clone with CLONE_NEWPID to create processes
/// in a new namespace instead of inheriting from parent.
///
/// # Arguments
///
/// * `name` - Process name
/// * `ppid` - Parent process ID
/// * `priority` - Process priority
/// * `target_ns` - The PID namespace to create the process in
///
/// # Returns
///
/// The new process's global PID on success
pub fn create_process_in_namespace<N: IntoProcessNameSnapshot>(
    name: N,
    ppid: ProcessId,
    priority: Priority,
    target_ns: crate::pid_namespace::PidNamespaceArc,
) -> Result<ProcessId, ProcessCreateError> {
    create_process_in_namespace_inner(name, ppid, priority, target_ns, false)
}

/// N4: Counterpart to [`create_process_in_namespace`] for `sys_clone` that
/// marks the child `procfs_unpublished = true` before `PROCESS_TABLE` insertion.
pub(crate) fn create_process_in_namespace_for_clone<N: IntoProcessNameSnapshot>(
    name: N,
    ppid: ProcessId,
    priority: Priority,
    target_ns: crate::pid_namespace::PidNamespaceArc,
) -> Result<ProcessId, ProcessCreateError> {
    create_process_in_namespace_inner(name, ppid, priority, target_ns, true)
}

fn create_process_in_namespace_inner<N: IntoProcessNameSnapshot>(
    name: N,
    ppid: ProcessId,
    priority: Priority,
    target_ns: crate::pid_namespace::PidNamespaceArc,
    procfs_unpublished: bool,
) -> Result<ProcessId, ProcessCreateError> {
    let name = name.into_process_name_snapshot();
    // R158-4 FIX: Reserve parent child slot BEFORE allocating any resources.
    reserve_child_slot(ppid)?;
    let mut slot_guard = ChildSlotGuard::new(ppid);

    // Allocate PID and kernel stack (same as create_process)
    // R106-11 (P0-4): Allocate PID via recycling scan with AlreadyMapped retry.
    let mut hint_guard = NEXT_PID_HINT.lock();

    const MAX_STACK_RETRIES: usize = PID_MAX;
    let mut stack_retries = 0;
    let mut flushed_pending_stacks = false;
    let (pid, stack_base, stack_top, stack_phys, stack_rcu) = loop {
        let pid = {
            let table = PROCESS_TABLE.read();
            // GAP-6: leave the reuse window only after a window's worth of
            // candidates were busy with deferred stack reclamation.
            let extend = stack_retries >= PID_REUSE_WINDOW;
            allocate_global_pid(&mut hint_guard, &table, table.capacity(), extend)?
        };

        match allocate_kernel_stack(pid) {
            Ok((base, top, phys, permit)) => break (pid, base, top, phys, permit),
            Err(KernelStackError::AlreadyMapped | KernelStackError::ReclaimPending) => {
                stack_retries += 1;
                if stack_retries >= MAX_STACK_RETRIES {
                    kprintln!(
                        "Error: all {} PID stack slots are still mapped or reclaim-pending",
                        stack_retries
                    );
                    return Err(ProcessCreateError::KernelStackAllocFailed(
                        KernelStackError::AlreadyMapped,
                    ));
                }
                let pid_max = PID_MAX.min(MAX_PID);
                *hint_guard = if pid >= pid_max { 1 } else { pid + 1 };
                continue;
            }
            Err(KernelStackError::AllocationFailed)
                if !flushed_pending_stacks
                    && (crate::kstack_flush::stats().pending > 0
                        || crate::kstack_flush::cached_frame_count() > 0)
                    && x86_64::instructions::interrupts::are_enabled() =>
            {
                flushed_pending_stacks = true;
                drop(hint_guard);
                crate::kstack_flush::complete_now();
                hint_guard = NEXT_PID_HINT.lock();
                continue;
            }
            Err(e) => {
                kprintln!(
                    "Error: Failed to allocate kernel stack for PID {}: {:?}",
                    pid,
                    e
                );
                return Err(ProcessCreateError::KernelStackAllocFailed(e));
            }
        }
    };

    let process = if ppid != 0 {
        if let Some(recycled) = try_pop_recycled_pcb_for_fork(pid, ppid, &name, priority) {
            recycled
        } else {
            match Process::try_new_pcb_inner(pid, ppid, name, priority, false) {
                Ok(process) => process,
                Err(error) => {
                    free_kernel_stack(pid, stack_base, stack_phys, stack_rcu);
                    return Err(error);
                }
            }
        }
    } else {
        match Process::try_new_pcb_inner(pid, ppid, name, priority, true) {
            Ok(process) => process,
            Err(error) => {
                free_kernel_stack(pid, stack_base, stack_phys, stack_rcu);
                return Err(error);
            }
        }
    };
    if ppid == 0 {
        let result = process.lock().initialize_standard_fds();
        if let Err(error) = result {
            free_kernel_stack(pid, stack_base, stack_phys, stack_rcu);
            return Err(error);
        }
    }

    // Set up kernel stack
    {
        let mut proc = process.lock();
        proc.kernel_stack = stack_base;
        proc.kernel_stack_top = stack_top;
        proc.kernel_stack_phys = Some(stack_phys);
        proc.kernel_stack_rcu = Some(stack_rcu);
    }

    // R101-1 FIX: Kernel-internal processes (ppid == 0) need explicit root credentials.
    if ppid == 0 {
        let mut proc = process.lock();
        proc.credentials
            .replace_unpublished(Credentials::with_ids(0, 0, 0, 0));
    }

    // Assign PID namespace chain using the specified target namespace.
    let pid_publication_sources =
        match crate::pid_namespace::assign_pid_chain(target_ns.clone(), pid) {
            Ok(chain) => {
                let Some(publication_sources) =
                    crate::pid_namespace::PidPublicationSources::from_chain(&chain)
                else {
                    let mut proc = process.lock();
                    proc.pid_ns_chain = chain;
                    drop(proc);
                    cleanup_unpublished_process_resources(&process, pid, stack_base, stack_phys);
                    return Err(ProcessCreateError::NamespaceError);
                };
                let mut proc = process.lock();
                proc.pid_ns_chain = chain;
                proc.pid_ns_for_children = target_ns;
                publication_sources
            }
            Err(e) => {
                // R104-2 FIX: Gate diagnostic println behind debug_assertions.
                kprintln!("Error: Failed to assign PID namespace chain: {:?}", e);
                let _ = e; // suppress unused warning in release
                cleanup_unpublished_process_resources(&process, pid, stack_base, stack_phys);
                // R106-11: PID reclaim is automatic — the slot is still None,
                // so the next allocate_global_pid() scan will find it.
                return Err(ProcessCreateError::NamespaceError);
            }
        };

    // Mount namespace: inherit from parent's mount_ns_for_children (or root for kernel threads)
    {
        let target_mnt_ns = if ppid == 0 {
            crate::mount_namespace::ROOT_MNT_NAMESPACE.clone()
        } else {
            let table = PROCESS_TABLE.lock();
            if let Some(Some(parent)) = table.get(ppid) {
                parent.lock().mount_ns_for_children.clone()
            } else {
                crate::mount_namespace::ROOT_MNT_NAMESPACE.clone()
            }
        };

        let mut proc = process.lock();
        proc.mount_ns = target_mnt_ns.clone();
        proc.mount_ns_for_children = target_mnt_ns;
        proc.procfs_unpublished = procfs_unpublished;
    }

    // RF180-16: hold the exact root-to-leaf namespace lifecycle sources across
    // PROCESS_TABLE publication. See create_process() for the lock-order proof.
    if let Err(error) = publish_process_with_pid_sources(
        &pid_publication_sources,
        &process,
        pid,
        ppid,
        &mut slot_guard,
    ) {
        cleanup_unpublished_process_resources(&process, pid, stack_base, stack_phys);
        return Err(error);
    }

    // Safe to release now — the PID slot is occupied in PROCESS_TABLE
    drop(hint_guard);

    if ppid == 0 {
        let cpuset_id = process.lock().cpuset_id;
        notify_cpuset_task_joined(cpuset_id);
    }

    // G.1 Observability: Register watchdog for hung-task detection.
    // Best-effort registration - failure is logged but doesn't fail process creation.
    let now_ms = time::current_timestamp_ms();
    let cfg = WatchdogConfig {
        task_id: pid as u64,
        timeout_ms: WATCHDOG_TIMEOUT_MS,
    };
    match register_watchdog(cfg, now_ms) {
        Ok(handle) => {
            process.lock().watchdog_handle = Some(handle);
        }
        Err(_) => {
            // R104-2 FIX: Gate diagnostic println behind debug_assertions.
            kprintln!(
                "  Warning: Failed to register watchdog for PID {} (slots full)",
                pid
            );
        }
    }

    // R104-2 FIX: Gate diagnostic println behind debug_assertions.
    {
        let proc = process.lock();
        klog!(
            Info,
            "Created process in namespace: PID={}, Name={}, Priority={}, NS={}",
            pid,
            proc.name,
            priority,
            proc.pid_ns_for_children.id().raw()
        );
    }

    Ok(pid)
}

/// 获取当前进程ID
///
/// R67-4 FIX: Reads from per-CPU storage to avoid cross-CPU races.
///
/// R91-1 FIX: Lock-free atomic load. Safe to call from any context including
/// IRQ handlers (timer ISR profiler sampling) without deadlock risk.
pub fn current_pid() -> Option<ProcessId> {
    let raw = CURRENT_PID.with(|pid| pid.load(Ordering::Relaxed));
    if raw == 0 {
        None
    } else {
        Some(raw)
    }
}

/// Non-blocking current-task KCOV access failure.
#[cfg(feature = "kcov")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KcovAccessError {
    NotInitialized,
    Contended,
    /// KCOV task state is never accessed from an IRQ handler.
    InterruptContext,
    /// The current CPU is not a registered, online topology member.
    CpuUnavailable,
}

/// Admit a KCOV task-buffer operation only from a stable, non-IRQ CPU.
///
/// R187-2 FIX: this makes the no-IRQ policy self-enforcing even when a caller
/// bypasses the outer `coverage::RecorderGuard`. R187-7 FIX: strict topology
/// admission refuses the legacy pre-SMP CPU-0 fallback before a KCOV static
/// slot can be selected.
#[cfg(feature = "kcov")]
#[inline]
fn try_pin_kcov_task_context() -> Result<cpu_local::CurrentCpuPin, KcovAccessError> {
    match cpu_local::try_current_online_cpu_in_non_task_context() {
        Some(false) => {}
        Some(true) => return Err(KcovAccessError::InterruptContext),
        None => return Err(KcovAccessError::CpuUnavailable),
    }

    #[cfg(all(test, feature = "kcov"))]
    // lint-fetch-add: allow — test-only attempt counter, never an ID/refcount.
    KCOV_TASK_PIN_ATTEMPTS.fetch_add(1, Ordering::Relaxed);

    let pin = cpu_local::try_pin_current_online_cpu().ok_or(KcovAccessError::CpuUnavailable)?;
    if pin.in_non_task_context() {
        return Err(KcovAccessError::InterruptContext);
    }
    Ok(pin)
}

/// Pin the current CPU for scheduler-side KCOV token publication.
///
/// Publication is an atomic pointer store, not coverage recording and not a
/// mutex acquisition. The scheduler deliberately executes it with IF masked
/// at the final switch boundary, so it must not use the broader task-context
/// gate above. The global NMI gate is likewise intentionally not consumed
/// here: an NMI on CPU A must not leave CPU B's outgoing token published across
/// a scheduler switch. This is a scheduler/syscall-init-only primitive; its
/// current CPU still rejects an actual accounted IRQ before pinning and retains
/// the same strict registered-and-online topology admission as the recorder.
#[cfg(feature = "kcov")]
#[inline]
fn try_pin_kcov_publication_context() -> Option<cpu_local::CurrentCpuPin> {
    if cpu_local::try_current_online_cpu_in_irq_context() != Some(false) {
        return None;
    }

    #[cfg(all(test, feature = "kcov"))]
    // lint-fetch-add: allow — test-only attempt counter, never an ID/refcount.
    KCOV_PUBLICATION_PIN_ATTEMPTS.fetch_add(1, Ordering::Relaxed);

    let pin = cpu_local::try_pin_current_online_cpu()?;
    if pin.in_irq() {
        return None;
    }
    Some(pin)
}

/// Capture the immutable token for a PCB while its lock is already held.
///
/// Once installed, task KCOV state is never moved or removed. The PCB itself is
/// stable inside its process Arc, so this pointer remains valid until teardown.
#[inline]
pub fn task_kcov_switch_token(proc: &Process) -> usize {
    #[cfg(feature = "kcov")]
    {
        return proc
            .kcov
            .as_ref()
            .map(|state| &state.buffer as *const Mutex<coverage::CoverageBuffer> as usize)
            .unwrap_or(0);
    }

    #[cfg(not(feature = "kcov"))]
    {
        let _ = proc;
        0
    }
}

/// Publish the selected task's KCOV mutex for this CPU.
///
/// The scheduler calls this at the final switch boundary, after scheduler-tail
/// hooks, so kernel work before the actual switch remains attributed to the
/// outgoing task. It intentionally supports the scheduler's IF-masked critical
/// section, while rejecting an accounted IRQ and an unavailable CPU. `sys_kcov_init`
/// also calls it after first-time installation for the already-running current task.
#[inline]
pub fn publish_current_kcov_token(token: usize) {
    #[cfg(feature = "kcov")]
    {
        let Some(pin) = try_pin_kcov_publication_context() else {
            return;
        };
        let Some(slot) = current_kcov_slot(pin.cpu_id()) else {
            return;
        };
        slot.store(
            token as *mut Mutex<coverage::CoverageBuffer>,
            Ordering::Release,
        );
    }

    #[cfg(not(feature = "kcov"))]
    let _ = token;
}

/// Run a short, allocation-free operation against the selected task's bitmap.
///
/// This path never consults `PROCESS_TABLE` and never locks a PCB. Preemption is
/// pinned only after IRQ and topology admission, and `try_lock` makes recursive
/// or concurrent KCOV access fail closed instead of spinning.
#[cfg(feature = "kcov")]
pub fn try_with_current_kcov<R>(
    f: impl FnOnce(&mut coverage::CoverageBuffer) -> R,
) -> Result<R, KcovAccessError> {
    let pin = try_pin_kcov_task_context()?;
    let slot = current_kcov_slot(pin.cpu_id()).ok_or(KcovAccessError::CpuUnavailable)?;
    let raw = slot.load(Ordering::Acquire);
    if raw.is_null() {
        return Err(KcovAccessError::NotInitialized);
    }

    // SAFETY: tokens point only at installed, immovable TaskKcovState mutexes.
    // The current task remains on-CPU while `pin` is live, and task teardown is
    // gated by `on_cpu`, so the PCB and this field cannot be destroyed here.
    let buffer = unsafe { &*raw };
    #[cfg(all(test, feature = "kcov"))]
    // lint-fetch-add: allow — test-only attempt counter, never an ID/refcount.
    KCOV_TRY_LOCK_ATTEMPTS.fetch_add(1, Ordering::Relaxed);
    let Some(mut coverage) = buffer.try_lock() else {
        return Err(KcovAccessError::Contended);
    };
    Ok(f(&mut coverage))
}

/// Best-effort KCOV recorder bridge for the task running on this CPU.
///
/// The coverage crate cannot depend on kernel_core without creating a Cargo
/// dependency cycle, so it calls this function through a boot-registered
/// function pointer. Unrelated process-table and PCB locks are deliberately
/// absent; IRQ/topology rejection and direct KCOV-buffer contention may drop an
/// edge. The inner `try_with_current_kcov` gate also protects direct callers
/// that bypass the coverage crate's outer recursion guard.
#[cfg(feature = "kcov")]
#[inline]
pub fn record_kcov_edge_for_current(edge_id: u32) {
    let _ = try_with_current_kcov(|coverage| coverage.record_edge(edge_id));
}

#[cfg(all(test, feature = "kcov"))]
mod kcov_task_tests {
    use super::*;

    fn class_snapshots() -> [mm::HeapAdmissionSnapshot; mm::HEAP_CLASS_COUNT] {
        core::array::from_fn(|index| mm::heap_class_snapshot(HeapClass::ALL[index]))
    }

    #[test]
    fn task_kcov_is_accounted_nonblocking_task_local_and_noninherited() {
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        publish_current_kcov_token(0);

        // Process::new lazily takes the static root mount namespace.  Its
        // permanent admitted "/" path is bootstrap state, not a process or
        // KCOV allocation, so initialize it before the exact teardown
        // baseline rather than mistaking one-time global setup for a leak.
        let root_mount_namespace = crate::mount_namespace::ROOT_MNT_NAMESPACE.clone();
        drop(root_mount_namespace);
        // R187-7: static token storage is capacity-bounded even if a future
        // topology admission bug presents an invalid logical CPU ID.
        assert!(current_kcov_slot(0).is_some());
        assert!(current_kcov_slot(cpu_local::MAX_CPUS - 1).is_some());
        assert!(current_kcov_slot(cpu_local::MAX_CPUS).is_none());
        assert!(current_kcov_slot(usize::MAX).is_none());

        let baseline = class_snapshots();
        let parent = Mutex::new(Process::new(
            0x4b43_4f56,
            1,
            alloc::string::String::from("kcov-parent"),
            120,
        ));
        // Process construction owns normal process/name allocations.  Capture
        // the KCOV-installation baseline only after those are established so
        // the following class-isolation assertion measures the bitmap alone.
        let pre_kcov_install = class_snapshots();
        let parent_state = TaskKcovState::try_new(17).expect("parent KCOV allocation");
        let parent_charge = parent_state._bitmap_charge.bytes();
        let parent_token = parent
            .lock()
            .install_task_kcov(parent_state)
            .expect("first parent KCOV install");

        let installed = class_snapshots();
        for (index, class) in HeapClass::ALL.into_iter().enumerate() {
            if class == HeapClass::Coverage {
                assert_eq!(
                    installed[index].committed_bytes,
                    pre_kcov_install[index].committed_bytes + parent_charge
                );
                assert_eq!(
                    installed[index].reserved_bytes,
                    pre_kcov_install[index].reserved_bytes
                );
            } else {
                assert_eq!(
                    installed[index], pre_kcov_install[index],
                    "KCOV allocation changed unrelated heap class {class:?}"
                );
            }
        }

        publish_current_kcov_token(parent_token);
        assert_eq!(
            current_kcov_slot(0)
                .expect("host KCOV slot")
                .load(Ordering::Acquire) as usize,
            parent_token,
            "ordinary scheduler-side publication must install the selected task token"
        );

        // R187-7: the early-safe NMI counter is global so it can reject
        // best-effort recording before CPU-local storage exists. A scheduler
        // switch on another CPU must still publish/clear its own token while
        // that global gate is set; otherwise an outgoing pointer can survive
        // into the next task. This hosted simulation models that unrelated-NMI
        // condition without claiming token publication is NMI-callable.
        let publication_pin_attempts = KCOV_PUBLICATION_PIN_ATTEMPTS.load(Ordering::Relaxed);
        cpu_local::nmi_enter();
        publish_current_kcov_token(0);
        let publication_during_nmi = current_kcov_slot(0)
            .expect("host KCOV slot")
            .load(Ordering::Acquire);
        let publication_nmi_pin_attempts = KCOV_PUBLICATION_PIN_ATTEMPTS.load(Ordering::Relaxed);
        cpu_local::nmi_exit();
        assert_eq!(
            publication_during_nmi,
            core::ptr::null_mut(),
            "a global NMI gate on another CPU must not retain a stale task token"
        );
        assert_eq!(
            publication_nmi_pin_attempts,
            publication_pin_attempts + 1,
            "topology-only scheduler publication must still acquire its stable CPU pin"
        );
        publish_current_kcov_token(parent_token);

        // R187-2/R187-7: token publication is scheduler-safe with IF masked,
        // but must still reject an actual IRQ before it pins or overwrites the
        // task-local slot. The real scheduler's `without_interrupts` section
        // has `irq_count == 0`; this synthetic hard IRQ covers the opposite
        // branch without attempting a privileged CLI instruction in hosted CI.
        let publication_pin_attempts = KCOV_PUBLICATION_PIN_ATTEMPTS.load(Ordering::Relaxed);
        cpu_local::current_cpu().irq_enter();
        publish_current_kcov_token(0);
        assert_eq!(
            current_kcov_slot(0)
                .expect("host KCOV slot")
                .load(Ordering::Acquire) as usize,
            parent_token,
            "IRQ-side publication must not clear the selected task token"
        );
        assert_eq!(
            KCOV_PUBLICATION_PIN_ATTEMPTS.load(Ordering::Relaxed),
            publication_pin_attempts,
            "IRQ-side publication must reject before a KCOV CPU pin"
        );
        cpu_local::current_cpu().irq_exit();

        // The scheduler path has IRQs masked but no accounted IRQ nesting;
        // its topology-only publication must remain functional so an outgoing
        // task token cannot survive into the next task's coverage path.
        publish_current_kcov_token(0);
        assert_eq!(
            current_kcov_slot(0)
                .expect("host KCOV slot")
                .load(Ordering::Acquire),
            core::ptr::null_mut(),
            "scheduler-side publication must be able to clear a stale task token"
        );
        publish_current_kcov_token(parent_token);
        try_with_current_kcov(coverage::CoverageBuffer::enable).expect("enable parent KCOV");

        // The recorder must work while the parent PCB lock is owned: it uses
        // only the published bitmap token and therefore cannot recurse here.
        {
            let parent_guard = parent.lock();
            let before = try_with_current_kcov(|buffer| buffer.edge_count())
                .expect("read parent count while PCB locked");
            record_kcov_edge_for_current(7);
            let after = try_with_current_kcov(|buffer| buffer.edge_count())
                .expect("record parent edge while PCB locked");
            assert_eq!(after, before + 1);
            drop(parent_guard);
        }

        // R187-2: the public task bridge must reject IRQ callers even when
        // they bypass coverage::RecorderGuard. It must neither take a pin nor
        // mutate the selected task's bitmap.
        let before_irq = try_with_current_kcov(|buffer| buffer.edge_count())
            .expect("read parent count before simulated IRQ");
        let preempt_before_irq = cpu_local::current_cpu()
            .preempt_count
            .load(Ordering::Relaxed);
        let pin_attempts_before_irq = KCOV_TASK_PIN_ATTEMPTS.load(Ordering::Relaxed);
        let try_lock_attempts_before_irq = KCOV_TRY_LOCK_ATTEMPTS.load(Ordering::Relaxed);
        cpu_local::current_cpu().irq_enter();
        record_kcov_edge_for_current(0x1872);
        assert_eq!(
            try_with_current_kcov(|buffer| buffer.edge_count()),
            Err(KcovAccessError::InterruptContext)
        );
        assert_eq!(
            cpu_local::current_cpu()
                .preempt_count
                .load(Ordering::Relaxed),
            preempt_before_irq,
            "IRQ rejection must happen before the KCOV task pin"
        );
        assert_eq!(
            KCOV_TASK_PIN_ATTEMPTS.load(Ordering::Relaxed),
            pin_attempts_before_irq,
            "direct IRQ bridge call must not attempt to pin a KCOV CPU"
        );
        assert_eq!(
            KCOV_TRY_LOCK_ATTEMPTS.load(Ordering::Relaxed),
            try_lock_attempts_before_irq,
            "direct IRQ bridge call must not attempt the KCOV mutex"
        );
        cpu_local::current_cpu().irq_exit();
        assert_eq!(
            try_with_current_kcov(|buffer| buffer.edge_count())
                .expect("read parent count after simulated IRQ"),
            before_irq,
            "direct IRQ bridge call must not record coverage"
        );

        // R187-2: NMI is independent of the normal IRQ nesting counter and
        // may preserve IF. The bridge must use the allocation-free NMI gate
        // before pinning or probing the KCOV mutex just as it does for IRQ.
        let before_nmi = try_with_current_kcov(|buffer| buffer.edge_count())
            .expect("read parent count before simulated NMI");
        let preempt_before_nmi = cpu_local::current_cpu()
            .preempt_count
            .load(Ordering::Relaxed);
        let pin_attempts_before_nmi = KCOV_TASK_PIN_ATTEMPTS.load(Ordering::Relaxed);
        let try_lock_attempts_before_nmi = KCOV_TRY_LOCK_ATTEMPTS.load(Ordering::Relaxed);
        cpu_local::nmi_enter();
        record_kcov_edge_for_current(0x1872_0001);
        let nmi_access = try_with_current_kcov(|buffer| buffer.edge_count());
        let nmi_preempt_count = cpu_local::current_cpu()
            .preempt_count
            .load(Ordering::Relaxed);
        let nmi_pin_attempts = KCOV_TASK_PIN_ATTEMPTS.load(Ordering::Relaxed);
        let nmi_try_lock_attempts = KCOV_TRY_LOCK_ATTEMPTS.load(Ordering::Relaxed);
        cpu_local::nmi_exit();
        assert_eq!(nmi_access, Err(KcovAccessError::InterruptContext));
        assert_eq!(
            nmi_preempt_count, preempt_before_nmi,
            "NMI rejection must happen before the KCOV task pin"
        );
        assert_eq!(
            nmi_pin_attempts, pin_attempts_before_nmi,
            "direct NMI bridge call must not attempt to pin a KCOV CPU"
        );
        assert_eq!(
            nmi_try_lock_attempts, try_lock_attempts_before_nmi,
            "direct NMI bridge call must not attempt the KCOV mutex"
        );
        assert_eq!(
            try_with_current_kcov(|buffer| buffer.edge_count())
                .expect("read parent count after simulated NMI"),
            before_nmi,
            "direct NMI bridge call must not record coverage"
        );

        // Direct bitmap contention must be try-only and mutation-free.
        let before_contention = try_with_current_kcov(|buffer| buffer.edge_count())
            .expect("parent count before contention");
        {
            let parent_guard = parent.lock();
            let held_buffer = parent_guard
                .kcov
                .as_ref()
                .expect("installed parent KCOV")
                .buffer
                .lock();
            assert_eq!(
                try_with_current_kcov(|buffer| {
                    buffer.record_edge(8);
                }),
                Err(KcovAccessError::Contended)
            );
            drop(held_buffer);
            drop(parent_guard);
        }
        assert_eq!(
            try_with_current_kcov(|buffer| buffer.edge_count())
                .expect("parent count after contention"),
            before_contention
        );

        // A second initialization is rejected without replacing or clearing
        // the original bitmap. The rejected owner is dropped outside the lock.
        let duplicate = TaskKcovState::try_new(17).expect("duplicate KCOV candidate");
        let rejected = {
            let mut parent_guard = parent.lock();
            parent_guard
                .install_task_kcov(duplicate)
                .expect_err("duplicate KCOV install must fail")
        };
        drop(rejected);
        assert_eq!(
            try_with_current_kcov(|buffer| buffer.edge_count()).expect("original bitmap retained"),
            before_contention
        );

        // A freshly constructed child starts without KCOV state; installing a
        // separate bitmap then proves switch-token attribution is task-local.
        let child = Mutex::new(Process::new(
            0x4b43_4f57,
            0x4b43_4f56,
            alloc::string::String::from("kcov-child"),
            120,
        ));
        assert_eq!(task_kcov_switch_token(&child.lock()), 0);
        let child_token = child
            .lock()
            .install_task_kcov(TaskKcovState::try_new(17).expect("child KCOV allocation"))
            .expect("first child KCOV install");
        publish_current_kcov_token(child_token);
        try_with_current_kcov(coverage::CoverageBuffer::enable).expect("enable child KCOV");
        record_kcov_edge_for_current(47);
        let child_count =
            try_with_current_kcov(|buffer| buffer.edge_count()).expect("child edge count");
        assert_eq!(child_count, 1);

        publish_current_kcov_token(parent_token);
        record_kcov_edge_for_current(31);
        let parent_count =
            try_with_current_kcov(|buffer| buffer.edge_count()).expect("parent edge count");
        assert_eq!(parent_count, before_contention + 1);
        publish_current_kcov_token(child_token);
        assert_eq!(
            try_with_current_kcov(|buffer| buffer.edge_count()).expect("child remains isolated"),
            child_count
        );

        publish_current_kcov_token(0);
        drop(child);
        drop(parent);
        assert_eq!(
            class_snapshots(),
            baseline,
            "KCOV teardown leaked admission"
        );

        // Exhaust only the dedicated Coverage class. Failure must neither
        // allocate/publish state nor perturb the already-full snapshot.
        let coverage_before = mm::heap_class_snapshot(HeapClass::Coverage);
        let headroom = coverage_before
            .capacity_bytes
            .checked_sub(coverage_before.committed_bytes + coverage_before.reserved_bytes)
            .expect("valid Coverage class snapshot");
        let exhaustion = try_reserve_heap(HeapClass::Coverage, headroom)
            .expect("fill remaining Coverage class headroom");
        let full = mm::heap_class_snapshot(HeapClass::Coverage);
        assert!(matches!(
            TaskKcovState::try_new(1),
            Err(coverage::CoverageAllocError::AllocationFailed)
        ));
        assert_eq!(mm::heap_class_snapshot(HeapClass::Coverage), full);
        assert_eq!(
            try_with_current_kcov(|buffer| buffer.edge_count()),
            Err(KcovAccessError::NotInitialized)
        );
        drop(exhaustion);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::Coverage),
            coverage_before
        );
    }
}

/// R106-1 FIX: 获取当前进程的 generation 值。
///
/// 与 `current_pid()` 配合使用，提供 (pid, generation) 二元组
/// 作为不可伪造的进程身份标识，防止 PID 复用后的授权继承。
pub fn current_generation() -> Option<u64> {
    let pid = current_pid()?;
    let process = get_process(pid)?;
    let proc = process.lock();
    Some(proc.generation)
}

/// GAP-6 W-3: wait resumes that rescanned into another block without reaping.
static WAIT_OVER_WAKES: AtomicU64 = AtomicU64::new(0);

/// Record one wait4/waitid resume that found nothing reapable (over-wake).
pub fn note_wait_over_wake() {
    // Diagnostic counter only; wrap is harmless. lint-fetch-add: allow
    WAIT_OVER_WAKES.fetch_add(1, Ordering::Relaxed);
}

/// Total over-wakes observed since boot (W-3 rubric counter).
pub fn wait_over_wake_count() -> u64 {
    WAIT_OVER_WAKES.load(Ordering::Relaxed)
}

/// #92: idle passes that found a runnable task in their own queue with no
/// reschedule pending, and armed their CPU. This counts false-to-true requests;
/// the dispatch selector still revalidates whether the candidate can run.
static IDLE_REARMS: AtomicU64 = AtomicU64::new(0);

/// C3 (#90): the task `pid` may have become dispatchable for some CPU.
///
/// Tells the work-stealing hint that the ready queue holding the task has
/// something new to look at (`steal_hint`). Call it after the change, while
/// the task's PCB lock is still held, for every event that can turn a queued
/// task into one some CPU may run: it becomes Ready, a stop is lifted, it
/// releases its CPU while Ready, or its CPU mask changes. One atomic load
/// and at most one increment; no lock, so it is safe in the timer interrupt.
///
/// C3 repair 3: the same event is published to `wait_kick`, which moves the
/// queue CPU's wait sequence and records a kick if that CPU is halted. It
/// sends nothing here.
#[inline]
pub fn note_publication(pid: ProcessId) {
    crate::steal_hint::hint().publish_pid(pid);
    crate::wait_kick::note_ready(pid);
}

/// Record one idle CPU that armed itself for a local candidate (#92).
pub fn note_idle_rearm() {
    // Diagnostic counter only; wrap is harmless. lint-fetch-add: allow
    IDLE_REARMS.fetch_add(1, Ordering::Relaxed);
}

/// Idle self-arms since boot (#92).
pub fn idle_rearm_count() -> u64 {
    IDLE_REARMS.load(Ordering::Relaxed)
}

/// GAP-6 F11 diagnostic (stress builds only): tick of the last console write.
/// The stress runner writes a marker every round, so a long silence means the
/// guest stopped making progress.
#[cfg(feature = "stall_dump")]
pub static LAST_CONSOLE_WRITE_TICK: AtomicU64 = AtomicU64::new(0);

/// GAP-6 F11 diagnostic: print every task's wait and reapability state. Uses
/// try-locks only and prints whatever it can reach; called once per stall.
#[cfg(feature = "stall_dump")]
pub fn dump_tasks_for_stall() {
    let Some(table) = PROCESS_TABLE.try_lock() else {
        klog_always!("STALL-DUMP tasks: PROCESS_TABLE busy");
        return;
    };
    for (pid, slot) in table.iter().enumerate() {
        let Some(process) = slot else {
            continue;
        };
        let Some(proc) = process.try_lock() else {
            klog_always!("STALL-DUMP task pid={} <PCB locked>", pid);
            continue;
        };
        let shown = proc.children.len().min(8);
        klog_always!(
            "STALL-DUMP task pid={} gen={} ppid={} tgid={} state={:?} waiting_child={:?} on_cpu={} switch_reap_pending={} teardown_done={} members={} pending_kill={} allowed_cpus={:#x} cpuset={:?} children={} {:?}",
            pid,
            proc.generation,
            proc.ppid,
            proc.tgid,
            proc.state,
            proc.waiting_child,
            proc.on_cpu.load(Ordering::Acquire),
            proc.switch_reap_pending.load(Ordering::Acquire),
            proc.teardown_done.load(Ordering::Acquire),
            proc.thread_group.members(),
            proc.pending_kill.load(Ordering::Acquire),
            proc.allowed_cpus,
            proc.cpuset_id,
            proc.children.len(),
            &proc.children[..shown]
        );
    }
}

/// GAP-6: per-CPU scheduler counters kept as pressure-run evidence and read
/// through `/proc/schedstat`. Statistics only: Relaxed, wrap is harmless.
static CPU_CONTEXT_SWITCHES: [AtomicU64; cpu_local::max_cpus()] =
    [const { AtomicU64::new(0) }; cpu_local::max_cpus()];
static CPU_MIGRATIONS_IN: [AtomicU64; cpu_local::max_cpus()] =
    [const { AtomicU64::new(0) }; cpu_local::max_cpus()];

/// Record one committed context switch on `cpu` (IRQ-safe, lock-free).
pub fn note_context_switch(cpu: usize) {
    if let Some(counter) = CPU_CONTEXT_SWITCHES.get(cpu) {
        // lint-fetch-add: allow (statistics counter)
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// Record one ready task moved onto `cpu`'s queue by stealing or balancing.
pub fn note_task_migration(cpu: usize) {
    if let Some(counter) = CPU_MIGRATIONS_IN.get(cpu) {
        // lint-fetch-add: allow (statistics counter)
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// C3 E1 (#90): reschedule and TLB-shootdown IPIs sent to each CPU, and the
/// handler runs on it. Counting by target needs no LAPIC read on the sending
/// side. These cumulative counts are sampled independently: handled may
/// temporarily exceed sent because send accounting follows the ICR write or
/// events occur between reads. The LAPIC can also coalesce sends, so their
/// difference is not a pending- or dropped-IPI count.
/// Statistics only: Relaxed, wrapping modulo 2^64.
static CPU_IPIS_SENT: [AtomicU64; cpu_local::max_cpus()] =
    [const { AtomicU64::new(0) }; cpu_local::max_cpus()];
static CPU_IPIS_HANDLED: [AtomicU64; cpu_local::max_cpus()] =
    [const { AtomicU64::new(0) }; cpu_local::max_cpus()];

/// Record one reschedule or TLB-shootdown IPI sent to `cpu` (IRQ-safe, lock-free).
pub fn note_ipi_sent(cpu: usize) {
    if let Some(counter) = CPU_IPIS_SENT.get(cpu) {
        // lint-fetch-add: allow (statistics counter)
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// Record one reschedule or TLB-shootdown IPI handler run on `cpu`.
pub fn note_ipi_handled(cpu: usize) {
    if let Some(counter) = CPU_IPIS_HANDLED.get(cpu) {
        // lint-fetch-add: allow (statistics counter)
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// `(IPIs sent to, IPIs handled on)` `cpu` since boot.
///
/// The two loads are not a coherent snapshot. For samples from the same boot,
/// compare each counter's wrapping interval delta separately; subtracting the
/// two fields does not measure outstanding or lost IPIs.
pub fn cpu_ipi_counters(cpu: usize) -> (u64, u64) {
    let load = |counters: &[AtomicU64]| {
        counters
            .get(cpu)
            .map_or(0, |counter| counter.load(Ordering::Relaxed))
    };
    (load(&CPU_IPIS_SENT), load(&CPU_IPIS_HANDLED))
}

/// The CPUs currently online, as a bit mask (for `/proc/schedstat`).
pub fn sched_online_cpu_mask() -> u64 {
    cpu_local::online_cpu_mask()
}

/// C3 repair 2 (#90): how `current_cpu_id()` finds the CPU, and the timer
/// tick's cross-checks against the LAPIC made so far on all CPUs.
pub fn cpu_identity_stats() -> (&'static str, u64) {
    (
        cpu_local::identity_method().name(),
        cpu_local::identity_checks_total(),
    )
}

/// `(context switches, migrations in)` recorded on `cpu` since boot.
pub fn cpu_sched_counters(cpu: usize) -> (u64, u64) {
    let load = |counters: &[AtomicU64]| {
        counters
            .get(cpu)
            .map_or(0, |counter| counter.load(Ordering::Relaxed))
    };
    (load(&CPU_CONTEXT_SWITCHES), load(&CPU_MIGRATIONS_IN))
}

/// R25-6 FIX: Get the size of a thread group (number of tasks sharing the same tgid).
///
/// Returns the count of active threads in the thread group identified by tgid.
/// Used to detect multi-threaded processes for seccomp TSYNC enforcement.
pub fn thread_group_size(tgid: ProcessId) -> usize {
    let table = PROCESS_TABLE.lock();
    table
        .iter()
        .filter(|slot| {
            if let Some(p) = slot {
                let p = p.lock();
                p.tgid == tgid
                    && p.state != ProcessState::Zombie
                    && p.state != ProcessState::Terminated
            } else {
                false
            }
        })
        .count()
}

/// R37-1 FIX: Count tasks sharing the same address space (CLONE_VM siblings).
///
/// Returns 0 if no valid memory_space is set.
///
/// R136-1 FIX: Counts all non-Terminated tasks, **including Zombie**.
/// This kernel defers page-table teardown to `cleanup_zombie()`, so a Zombie
/// process retains its `memory_space` reference until reaped. Excluding zombies
/// allowed `sys_exec()` to see `share_count == 1` and free the old CR3 while an
/// unreaped CLONE_VM zombie still held a reference — causing a double-free when
/// `cleanup_zombie()` later freed the same address space.
///
/// Note: `non_thread_group_vm_share_count()` (used for seccomp TSYNC) still
/// excludes zombies because TSYNC only cares about live tasks that can execute
/// seccomp filters.
pub fn address_space_share_count(memory_space: usize) -> usize {
    if memory_space == 0 {
        return 0;
    }
    let table = PROCESS_TABLE.lock();
    table
        .iter()
        .filter(|slot| {
            if let Some(p) = slot {
                let p = p.lock();
                p.memory_space == memory_space && p.state != ProcessState::Terminated
            } else {
                false
            }
        })
        .count()
}

/// GAP-5 leader exec: tasks outside `group` that share `memory_space`, such as
/// a `CLONE_VM` child that is not a thread. Zombies count, as in
/// `address_space_share_count`. Call with no lock held.
pub(crate) fn address_space_foreign_sharers(
    memory_space: usize,
    group: &Arc<ThreadGroup>,
) -> usize {
    if memory_space == 0 {
        return 0;
    }
    let table = PROCESS_TABLE.lock();
    table
        .iter()
        .flatten()
        .filter(|process| {
            let p = process.lock();
            p.memory_space == memory_space
                && p.state != ProcessState::Terminated
                && !Arc::ptr_eq(&p.thread_group, group)
        })
        .count()
}

/// R181-3 FIX: lock-order-safe CLONE_VM share re-count for callers that HOLD a
/// Process::inner lock (the cgroupfs/attach migration window). The blocking
/// `address_space_share_count` takes PROCESS_TABLE then locks every
/// Process::inner — calling it while holding one Process::inner inverts the
/// Level-5 order (ABBA). This variant fails CLOSED instead of blocking:
///
/// - `PROCESS_TABLE` is acquired via `try_lock`; contention aborts the count.
/// - The slot whose lock the CALLER already holds (`held_pid`) is counted
///   WITHOUT locking (the caller holds it; its membership cannot change).
/// - Every other slot uses `try_lock`; ANY contended sibling aborts the count
///   (a skipped sibling could be the CLONE_VM partner we exist to detect —
///   skipping would silently under-count, re-opening the bypass).
///
/// Returns `Some(count)` on a complete observation, `None` on any contention.
/// Callers treat `None` as EBUSY (transient; userspace retries).
pub fn try_address_space_share_count_holding(
    memory_space: usize,
    held_pid: ProcessId,
) -> Option<usize> {
    if memory_space == 0 {
        return Some(0);
    }
    // D2-ARC: reimplemented on the ProcessRegistryTxn combinator with provably
    // identical observable semantics to the original hand-rolled scan:
    //   - same table try_lock (contention → None via `.ok()`),
    //   - same ascending per-slot try_lock-check-drop with abort-on-ANY-contention
    //     (the `?` inside the visit propagates Contention exactly like the old `?`),
    //   - `held_pid` counted +1 IFF its slot is occupied (`contains` replicates the
    //     old `let Some(p) = slot else { continue }` guard before the held_pid arm;
    //     the caller-held-lock membership argument is unchanged — the caller holds
    //     this PCB's Process::inner and has already verified its memory_space),
    //   - same predicate, same alloc-free property, same lock hold windows.
    // OrderViolation/TooManyGuards are unreachable here (no TxnProcessGuards taken),
    // so `.ok()` maps exactly the original None-on-contention surface. Both
    // production callers (sys_cgroup_attach R181-3 arm; cgroupfs cgroup.procs arm)
    // remain byte-for-byte untouched — the narrowest honest adoption.
    with_process_registry_txn(|txn| {
        let mut count = 0usize;
        txn.try_visit_all_except(Some(held_pid), |_pid, p| {
            if p.memory_space == memory_space && p.state != ProcessState::Terminated {
                count += 1;
            }
        })?;
        if txn.contains(held_pid) {
            count += 1;
        }
        Ok(count)
    })
    .ok()
}

/// Bounded retry budget for `try_address_space_share_count_holding` transient
/// `PROCESS_TABLE` / sibling-PCB `try_lock` contention during cgroup migration.
pub const CGROUP_MIGRATE_SHARE_RETRIES: usize = 64;

/// Number of initial short exponential spin-pause retries before yielding the
/// CPU (with all locks dropped) so a preempted lock holder can make progress.
pub const CGROUP_MIGRATE_SPIN_RETRIES: usize = 16;

/// Failure reasons for [`lock_for_exclusive_address_space`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExclusiveAddressSpaceError {
    /// `proc.memory_space` changed between preflight and lock acquisition.
    MemorySpaceChanged,
    /// Authoritative under-lock recount observed a shared `CLONE_VM` space.
    Shared(usize),
    /// Transient `PROCESS_TABLE` / sibling lock contention exhausted retries.
    Contended,
}

/// Pure spin-pause backoff between bounded cgroup-migration share-count retries.
///
/// Safe to invoke when an outer caller may still hold a non-process lock (for
/// example, VFS `FileHandle::offset` across `cgroupfs` `inode.write_at()`),
/// because this helper never yields or enters the scheduler.
#[inline]
pub fn cgroup_migrate_spin_backoff(attempt: usize) {
    for _ in 0..(1usize << attempt.min(6)) {
        core::hint::spin_loop();
    }
}

/// Lock-free backoff between cgroup-migration share-count retries.
///
/// # Safety / Lock Discipline
/// Caller MUST hold zero spinlocks (`Process::inner`, `PROCESS_TABLE`, VFS
/// file-offset locks, etc.) before invoking this helper because attempts
/// `>= CGROUP_MIGRATE_SPIN_RETRIES` may voluntarily yield the CPU when
/// interrupts are enabled.
#[inline]
pub fn cgroup_migrate_contention_backoff(attempt: usize) {
    if attempt < CGROUP_MIGRATE_SPIN_RETRIES {
        cgroup_migrate_spin_backoff(attempt);
    } else {
        #[cfg(test)]
        {
            core::hint::spin_loop();
        }
        #[cfg(not(test))]
        {
            if x86_64::instructions::interrupts::are_enabled() {
                crate::scheduler_hook::yield_reschedule();
            } else {
                core::hint::spin_loop();
            }
        }
    }
}

/// Acquire `process.lock()` and authoritatively verify that `expected_memory_space`
/// is unchanged and unshared (`count <= 1`), retrying bounded transient
/// `try_lock` contention from `recount` with `process.lock()` dropped between
/// attempts so Level-5 lock ordering (`PROCESS_TABLE -> Process::inner`) is
/// strictly preserved and unrelated sibling lock holders (e.g., parent in
/// `waitpid`) do not cause spurious `EAGAIN` failures.
pub fn lock_for_exclusive_address_space_with<'a, F, B>(
    process: &'a OwnerCpuMutex<Process>,
    expected_memory_space: usize,
    mut recount: F,
    mut backoff: B,
) -> Result<crate::owner_lock::OwnerCpuMutexGuard<'a, Process>, ExclusiveAddressSpaceError>
where
    F: FnMut(usize) -> Option<usize>,
    B: FnMut(usize),
{
    for attempt in 0..CGROUP_MIGRATE_SHARE_RETRIES {
        let proc = process.lock();
        if proc.memory_space != expected_memory_space {
            return Err(ExclusiveAddressSpaceError::MemorySpaceChanged);
        }
        if expected_memory_space == 0 {
            return Ok(proc);
        }
        match recount(expected_memory_space) {
            Some(count) if count <= 1 => return Ok(proc),
            Some(count) => return Err(ExclusiveAddressSpaceError::Shared(count)),
            None => {
                drop(proc);
                if attempt + 1 >= CGROUP_MIGRATE_SHARE_RETRIES {
                    return Err(ExclusiveAddressSpaceError::Contended);
                }
                backoff(attempt);
            }
        }
    }
    Err(ExclusiveAddressSpaceError::Contended)
}

/// Production entry point for [`lock_for_exclusive_address_space_with`] using
/// an O(1) sole-owner `Arc::strong_count(&proc.mm) == 1` fast path before
/// falling back to [`try_address_space_share_count_holding`] and
/// [`cgroup_migrate_contention_backoff`].
///
/// Every `CLONE_VM` sharer clones `proc.mm` alongside copying `memory_space`
/// (the same invariant relied on by `cleanup_zombie()`). Observing
/// `Arc::strong_count(&proc.mm) == 1` while holding `proc.lock()` therefore
/// proves no other live task or zombie shares `proc.memory_space`, avoiding
/// O(PROCESS_TABLE) scans and foreign PCB `try_lock` contention on single-owner
/// migrations. Any transient or permanent extra `mm` reference conservatively
/// falls through to the existing fail-closed table recount.
pub fn lock_for_exclusive_address_space<'a>(
    process: &'a ProcessArc,
    pid: ProcessId,
    expected_memory_space: usize,
) -> Result<crate::owner_lock::OwnerCpuMutexGuard<'a, Process>, ExclusiveAddressSpaceError> {
    {
        let proc = process.lock();
        if proc.memory_space != expected_memory_space {
            return Err(ExclusiveAddressSpaceError::MemorySpaceChanged);
        }
        if expected_memory_space == 0 || Arc::strong_count(&proc.mm) == 1 {
            return Ok(proc);
        }
    }
    lock_for_exclusive_address_space_with(
        process,
        expected_memory_space,
        |ms| try_address_space_share_count_holding(ms, pid),
        cgroup_migrate_contention_backoff,
    )
}

/// D2-ARC second consumer: fail-closed under-held-`Process::inner` recount of the
/// seccomp isolation predicates. Returns `Some((thread_group_count,
/// pure_vm_sibling_count))` on a complete observation, `None` on any contention.
///
/// Mirrors `thread_group_size` (self-inclusive; excludes Zombie+Terminated) and
/// `non_thread_group_vm_share_count` (excludes same-tgid tasks + Zombie+Terminated;
/// 0 for `memory_space == 0`) EXACTLY, but never blocks — the blocking scans would
/// ABBA-invert Level-5 `PROCESS_TABLE → Process::inner` when called under a held
/// `Process::inner` (the R181-3 rationale). The caller must hold `held_pid`'s
/// `Process::inner` and pass `held_tgid`/`held_memory_space` read UNDER that lock;
/// the held task is live by contract (executing a syscall), so the `contains` leg
/// counts it into `threads` unconditionally.
///
/// SEVERITY NOTE (see the seccomp call sites): this recount NARROWS the stale-
/// preflight window but does NOT close the R37-1 TSYNC TOCTOU — it is
/// defense-in-depth, not a race fix. A residual recount→commit window remains (the
/// caller's held lock never blocks a sibling's clone; the clone gate checks only
/// the cloning task's own `seccomp_installing`), and post-install an unfiltered
/// TSYNC-admitted sibling can still clone a pure-VM task (TSYNC does not fan the
/// filter out). The R37-1 TSYNC residual stays OPEN (clone-side space-member gate).
pub fn try_seccomp_isolation_recount_holding(
    held_pid: ProcessId,
    held_tgid: ProcessId,
    held_memory_space: usize,
) -> Option<(usize, usize)> {
    with_process_registry_txn(|txn| {
        let mut threads = 0usize;
        let mut vm_siblings = 0usize;
        txn.try_visit_all_except(Some(held_pid), |_pid, p| {
            if matches!(p.state, ProcessState::Zombie | ProcessState::Terminated) {
                return;
            }
            if p.tgid == held_tgid {
                threads += 1;
            } else if held_memory_space != 0 && p.memory_space == held_memory_space {
                vm_siblings += 1;
            }
        })?;
        if txn.contains(held_pid) {
            threads += 1;
        }
        Ok((threads, vm_siblings))
    })
    .ok()
}

// D3-ARC-MM-SHARED: The following sync_vm_siblings_* functions have been deleted.
// With shared MmState (Arc<Mutex<MmState>>), CLONE_VM siblings share a single
// MmState instance. Mutations are automatically visible to all siblings through
// the shared Arc, eliminating the need for cross-task propagation:
//   - atomic_remove_mmap_region()
//   - atomic_mprotect_prot_none_transition() / atomic_mprotect_to_prot_none()
//   - sync_vm_siblings_remove_mmap()
//   - sync_vm_siblings_split_region()
//   - sync_vm_siblings_brk()
//   - sync_vm_siblings_add_mmap()
//   - sync_vm_siblings_mprotect_flags()
//   - reconcile_clone_vm_mmap_regions()

/// R37-1 FIX (Codex review): Count CLONE_VM siblings that are NOT in the same thread group.
///
/// CLONE_THREAD siblings share memory_space AND have the same tgid - these can be TSYNC'd.
/// Pure CLONE_VM siblings share memory_space but have DIFFERENT tgid - these cannot be TSYNC'd.
///
/// This function returns the count of processes that share the same memory_space but have
/// a different tgid than the caller. If count > 0, TSYNC must be rejected.
pub fn non_thread_group_vm_share_count(memory_space: usize, caller_tgid: ProcessId) -> usize {
    if memory_space == 0 {
        return 0;
    }
    let table = PROCESS_TABLE.lock();
    table
        .iter()
        .filter(|slot| {
            if let Some(p) = slot {
                let p = p.lock();
                p.memory_space == memory_space
                    && p.tgid != caller_tgid // Different thread group = pure CLONE_VM sibling
                    && p.state != ProcessState::Zombie
                    && p.state != ProcessState::Terminated
            } else {
                false
            }
        })
        .count()
}

// ============================================================================
// D2-ARC-CLONE-LOCK: ProcessRegistryTransaction — fail-closed cross-registry
// try-lock API (Level-5 PROCESS_TABLE + Process::inner).
//
// This is the SANCTIONED way to observe PROCESS_TABLE (Level 5) while a
// Process::inner (Level 5) is already held. ALL acquisition inside it is
// try-only and fail-closed (Contention aborts; callers surface EAGAIN/EBUSY), so
// no blocking cycle can ever form — deadlock-freedom derives SOLELY from try-only
// acquisition. It generalizes the R181-3 primitive's already-proven
// try-lock-under-held-Process::inner profile (the documented Level-5 exception).
//
// This is NOT transactional memory: there is no mutation journal and no rollback.
// Consumers MUST validate-everything-then-mutate — all fallible observation under
// the txn, any mutation only AFTER the txn returns Ok — so an Err return leaves
// state untouched by construction.
//
// FORBIDDEN inside the closure (same-CPU silent infinite spin that lockdep CANNOT
// catch — PROCESS_TABLE / Process::inner are plain spin::Mutex, not LockdepMutex):
//   - anything that (re)acquires PROCESS_TABLE or blocking-locks a Process::inner:
//     get_process / try_get_process / current_generation / thread_group_size /
//     address_space_share_count / non_thread_group_vm_share_count /
//     process_table_snapshot;
//   - any allocation (RF180-44): no Vec / format! / klog! while the table is held;
//   - no sleep, no user copy, no driver IO, no blocking lock.
// Not for IRQ context (IRQ table readers use the try_get_process tri-state,
// R171-G5-1). Nested with_process_registry_txn fails closed as Contention
// (spin try_lock on the self-held table returns None).
//
// Guard-ordering rule: multiple caller-held TxnProcessGuards must be acquired in
// strictly-ascending pid order (runtime-enforced by register(), max 4). This is a
// determinism/hygiene contract only — it is NOT what makes the API safe.
// try_visit_all_except's TRANSIENT per-slot guards are EXEMPT from this rule (they
// may try-lock pids below a held guard) and are safe SOLELY because acquisition is
// try-only with the guard dropped before the next slot. No blocking variant of the
// scan may EVER be added on the strength of the ordering discipline.
// ============================================================================

/// Error from a process-registry transaction. Every variant means "observation
/// incomplete, nothing mutated" — callers map it to EAGAIN/EBUSY (transient).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryTxnError {
    /// A try-lock (table or a PCB) was contended — abort, nothing acquired.
    Contention,
    /// The requested pid has no live table slot.
    NotFound,
    /// Same-pid re-lock, or out-of-ascending-order acquisition of a held guard.
    OrderViolation,
    /// More than MAX_TXN_GUARDS simultaneous caller-held guards requested.
    TooManyGuards,
}

/// Max simultaneously caller-held `TxnProcessGuard`s. No production site holds >1
/// published PCB guard; 4 is headroom. The fixed array keeps the txn alloc-free.
pub const MAX_TXN_GUARDS: usize = 4;

/// A process-registry transaction. Holds ONLY a reborrow of the entry-frame-owned
/// `PROCESS_TABLE` guard (never process guards → non-self-referential) plus a fixed
/// held-pid registry. `Cell` makes it `!Sync`, which is correct: single-thread
/// closure scope.
pub struct ProcessRegistryTxn<'t> {
    table: &'t AdmittedVec<Option<ProcessArc>>,
    held: Cell<[Option<ProcessId>; MAX_TXN_GUARDS]>,
}

/// A locked PCB handed to the caller by `try_lock_process`. Its lifetime is bound
/// to `&'a self` (the txn), so it cannot escape the closure. `Drop` unregisters the
/// pid from the held registry BEFORE the inner guard releases the lock — the only
/// inconsistency window is held-but-unregistered, which fails CLOSED.
pub struct TxnProcessGuard<'a, 't> {
    txn: &'a ProcessRegistryTxn<'t>,
    pid: ProcessId,
    guard: crate::owner_lock::OwnerCpuMutexGuard<'a, Process>,
}

impl core::ops::Deref for TxnProcessGuard<'_, '_> {
    type Target = Process;
    fn deref(&self) -> &Process {
        &self.guard
    }
}

impl core::ops::DerefMut for TxnProcessGuard<'_, '_> {
    fn deref_mut(&mut self) -> &mut Process {
        &mut self.guard
    }
}

impl Drop for TxnProcessGuard<'_, '_> {
    fn drop(&mut self) {
        self.txn.unregister(self.pid);
    }
}

impl<'t> ProcessRegistryTxn<'t> {
    /// Register a caller-held pid: reject same-pid re-lock and descending order
    /// (both → OrderViolation), else claim the first free slot (else TooManyGuards).
    fn register(&self, pid: ProcessId) -> Result<(), RegistryTxnError> {
        let mut slots = self.held.get();
        for s in slots.iter() {
            if let Some(h) = s {
                if *h == pid || pid < *h {
                    return Err(RegistryTxnError::OrderViolation);
                }
            }
        }
        for s in slots.iter_mut() {
            if s.is_none() {
                *s = Some(pid);
                self.held.set(slots);
                return Ok(());
            }
        }
        Err(RegistryTxnError::TooManyGuards)
    }

    fn unregister(&self, pid: ProcessId) {
        let mut slots = self.held.get();
        for s in slots.iter_mut() {
            if *s == Some(pid) {
                *s = None;
                break;
            }
        }
        self.held.set(slots);
    }

    /// Try-lock a PCB by pid, returning a guard the caller holds in a local.
    /// NEVER txn-lock a pid whose `Process::inner` you already hold OUTSIDE the txn
    /// (pass it as `skip_pid` to scans instead) — spin try_lock would see it as
    /// contention and abort cleanly, but it is a contract violation.
    pub fn try_lock_process<'a>(
        &'a self,
        pid: ProcessId,
    ) -> Result<TxnProcessGuard<'a, 't>, RegistryTxnError> {
        let arc = self
            .table
            .get(pid)
            .and_then(|slot| slot.as_ref())
            .ok_or(RegistryTxnError::NotFound)?;
        self.register(pid)?;
        match arc.try_lock() {
            Some(guard) => Ok(TxnProcessGuard {
                txn: self,
                pid,
                guard,
            }),
            None => {
                self.unregister(pid);
                Err(RegistryTxnError::Contention)
            }
        }
    }

    /// Lockless check: does `pid` currently occupy a live table slot? Used to count
    /// a caller-held pid (whose `Process::inner` the caller already holds) without
    /// re-locking it — the R181-3 held-leg argument.
    pub fn contains(&self, pid: ProcessId) -> bool {
        self.table
            .get(pid)
            .map(|slot| slot.is_some())
            .unwrap_or(false)
    }

    /// Visit every live PCB except `skip_pid` and any caller-held txn pids (the
    /// holder observes those via its own guards). Per-slot try-lock-check-drop with
    /// abort-on-ANY-contention — identical hold-window profile to the R181-3 scan.
    pub fn try_visit_all_except(
        &self,
        skip_pid: Option<ProcessId>,
        mut visit: impl FnMut(ProcessId, &Process),
    ) -> Result<(), RegistryTxnError> {
        let held = self.held.get();
        for (pid, slot) in self.table.iter().enumerate() {
            let Some(arc) = slot.as_ref() else { continue };
            if Some(pid) == skip_pid {
                continue;
            }
            if held.iter().any(|h| *h == Some(pid)) {
                continue;
            }
            let guard = arc.try_lock().ok_or(RegistryTxnError::Contention)?;
            visit(pid, &guard);
            // guard drops here, before the next slot — never 2 transient held.
        }
        Ok(())
    }
}

/// Fixture-injectable core of the transaction (RF180-44 retirement-test precedent):
/// acquires the table guard in THIS frame (drops strictly after every process guard
/// — borrow-checker enforced), builds the txn over a reborrow, runs `f`.
fn with_registry_txn_on<T>(
    table: &OwnerCpuRwLock<AdmittedVec<Option<ProcessArc>>>,
    f: impl FnOnce(&ProcessRegistryTxn<'_>) -> Result<T, RegistryTxnError>,
) -> Result<T, RegistryTxnError> {
    let guard = table.try_lock().ok_or(RegistryTxnError::Contention)?;
    let txn = ProcessRegistryTxn {
        table: &guard,
        held: Cell::new([None; MAX_TXN_GUARDS]),
    };
    f(&txn)
}

/// Run a fail-closed transaction against the global `PROCESS_TABLE`. See the module
/// contract above: NOT transactional memory (validate-everything-then-mutate), no
/// allocation / klog / blocking lock inside the closure, not for IRQ context.
pub fn with_process_registry_txn<T>(
    f: impl FnOnce(&ProcessRegistryTxn<'_>) -> Result<T, RegistryTxnError>,
) -> Result<T, RegistryTxnError> {
    with_registry_txn_on(&PROCESS_TABLE, f)
}

///
/// Returns a Vec of all PIDs that have live process entries.
///
/// R165-15 FIX: Build the snapshot with a fallible allocation (`try_reserve_exact`)
/// instead of an infallible `.collect()`, which would abort the kernel on OOM.
/// Returns `None` when the snapshot allocation fails so callers can degrade
/// gracefully rather than panic. The reservation is exact (sized to the live
/// slot count) and bounded by the process table length (≤ PID_MAX + 1 slots).
pub fn process_table_snapshot() -> Option<alloc::vec::Vec<ProcessId>> {
    let table = PROCESS_TABLE.lock();
    let live = table.iter().filter(|slot| slot.is_some()).count();
    let mut pids: alloc::vec::Vec<ProcessId> = alloc::vec::Vec::new();
    pids.try_reserve_exact(live).ok()?;
    for (i, slot) in table.iter().enumerate() {
        if slot.is_some() {
            pids.push(i);
        }
    }
    Some(pids)
}

/// R152-10 FIX: Atomically mark all threads in a thread group for exit.
///
/// Holds PROCESS_TABLE lock while iterating and marking, preventing a concurrent
/// sys_clone(CLONE_THREAD) from creating a new thread that escapes the exit_group.
/// Returns the number of siblings marked for exit.
/// RF178-35: group membership is authorized by the shared exit-token identity,
/// not a reusable numeric TGID. The table lock still closes clone insertion.
pub fn request_exit_group_atomic(
    caller_pid: ProcessId,
    group_exit_token: &Arc<ThreadGroup>,
    exit_code: i32,
) -> usize {
    let table = PROCESS_TABLE.lock();
    // GAP-5 slice 4: `members` changes only under this lock and counts the
    // caller, so a lone member has no sibling to mark and skips the scan.
    if group_exit_token.members() <= 1 {
        return 0;
    }
    let mut marked = 0usize;
    let mut post = FatalExitPost::None;
    let now_tick = crate::get_ticks();
    for (i, slot) in table.iter().enumerate() {
        let pid = i;
        if pid == caller_pid {
            continue; // Skip caller — it will self-terminate
        }
        if let Some(proc_arc) = slot {
            let mut proc = proc_arc.lock();
            if Arc::ptr_eq(&proc.thread_group, group_exit_token)
                && !matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            {
                let request = request_process_exit_locked(&mut proc, exit_code, now_tick);
                if request != FatalExitPost::None {
                    marked += 1;
                    post = post.merge(request);
                }
            }
        }
    }
    // RF178-35: never send an IPI while PROCESS_TABLE or a sibling PCB is held.
    drop(table);
    let _ = finish_process_exit_request(post);
    marked
}

/// GAP-5 exec step 2: an exec that a non-leader T hands its group leader L,
/// which runs it under the group's PID (the PID fixes the kernel stack and
/// every PID-keyed registration, so T cannot take it over). Built by T,
/// stored only in L's PCB, taken only by L.
pub struct ExecHandoff {
    pub(crate) elf_data: crate::elf_loader::ExecImage,
    pub(crate) argv: Vec<Vec<u8>>,
    pub(crate) envp: Vec<Vec<u8>>,
    pub(crate) execfn: Vec<u8>,
    /// N4: Pre-admitted VFS-resolved canonical `/proc/[pid]/exe` path for the
    /// final ELF leaf (`None` for anonymous `sys_spawn_image`).
    pub(crate) exe_path: Option<PreparedExePath>,
    pub(crate) thread: HandoffThreadState,
    /// The exec front-end's staging admission; held until L's exec returns.
    pub(crate) peak: Option<mm::TransientPeakGuard>,
    /// User address of T's trampoline (mapped before the handoff is built).
    stub_va: u64,
}

impl core::fmt::Debug for ExecHandoff {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExecHandoff")
            .field("image_len", &self.elf_data.len())
            .field("thread", &self.thread)
            .field("stub_va", &self.stub_va)
            .finish_non_exhaustive()
    }
}

/// GAP-5 exec step 2: handoffs stored in some leader's PCB, so the timer-IRQ
/// hook can skip its lookup on the common path.
static EXEC_HANDOFFS_PENDING: AtomicUsize = AtomicUsize::new(0);

/// Take the handoff out of `proc` (caller holds its guard).
fn take_handoff_locked(proc: &mut Process) -> Option<Box<ExecHandoff>> {
    let handoff = proc.exec_handoff.take()?;
    EXEC_HANDOFFS_PENDING.fetch_sub(1, Ordering::AcqRel);
    Some(handoff)
}

/// Tracing relationship moved from a non-leader thread `T` to its group leader
/// `L` across `execve` handoff (`de_thread`), keeping `ACTIVE_PTRACE_COUNT` and
/// `tracer.ptrace_attached_count` exact through commit or abandonment.
#[derive(Debug, Clone, Copy)]
pub struct PtraceExecTransfer {
    pub(crate) tracee_generation: u64,
    pub(crate) tracer_pid: ProcessId,
    pub(crate) tracer_generation: u64,
    pub(crate) privileged_attach: bool,
    pub(crate) seized: bool,
    pub(crate) options: u32,
    pub(crate) syscall_stop: bool,
    pub(crate) request_stop_sig: u8,
    pub(crate) stop_event_code: u8,
    pub(crate) interrupt_pending: bool,
    pub(crate) siginfo: [u8; 128],
    pub(crate) siginfo_valid: bool,
    pub(crate) siginfo_uid_pending: bool,
}

/// T's own state that Linux keeps across exec and that can differ from L's
/// here. Everything else a thread has is shared with L (credentials, the
/// capability table, dispositions) or fixed for the group (cgroup, the
/// namespaces `unshare`/`setns` refuse to change in a group).
#[derive(Debug)]
pub struct HandoffThreadState {
    pub(crate) blocked: u64,
    /// T's thread-directed pending signals; they replace L's own.
    pub(crate) pending: u64,
    pub(crate) rlimits: [RLimit; RLIMIT_NLIMITS],
    pub(crate) allowed_cpus: u64,
    pub(crate) seccomp_state: SeccompState,
    pub(crate) seccomp_generation: u64,
    pub(crate) pledge_state: Option<PledgeState>,
    pub(crate) spec_ctrl_flags: u8,
    pub(crate) pid_ns_for_children: crate::pid_namespace::PidNamespaceArc,
    /// T's fd table and fs context, when they are not L's
    /// (`CLONE_FILES` and `CLONE_FS` are optional for threads). The handoff
    /// holds its own owner count on the table (`add_owner` when built), so
    /// T's exit cannot close it first; L inherits that count, and a handoff
    /// that never runs gives it back (`discard_exec_handoff`).
    pub(crate) files: Option<Arc<FilesTable>>,
    pub(crate) fs: Option<Arc<crate::fs_context::FsContextHandle>>,
    /// Former global TID of the exec'ing non-leader thread `T`.
    pub(crate) exec_former_tid: ProcessId,
    /// `T`'s former TID translated into the tracer's PID namespace while `T`
    /// was still live (before `T` exits and detaches from its PID namespace).
    pub(crate) exec_former_tid_in_tracer_ns: Option<ProcessId>,
    /// Moved ptrace relationship owned by this handoff while in flight.
    pub(crate) ptrace_transfer: Option<PtraceExecTransfer>,
}

impl ExecHandoff {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new(
        elf_data: crate::elf_loader::ExecImage,
        argv: Vec<Vec<u8>>,
        envp: Vec<Vec<u8>>,
        execfn: Vec<u8>,
        exe_path: Option<PreparedExePath>,
        thread: HandoffThreadState,
        peak: Option<mm::TransientPeakGuard>,
        stub_va: u64,
    ) -> Result<Box<Self>, AllocError> {
        Box::try_new(Self {
            elf_data,
            argv,
            envp,
            execfn,
            exe_path,
            thread,
            peak,
            stub_va,
        })
    }
}

/// Release or restore an in-flight `PtraceExecTransfer` from an abandoned
/// `ExecHandoff` (called with no PCB lock held).
pub fn restore_or_release_ptrace_transfer(original_tid: ProcessId, transfer: PtraceExecTransfer) {
    let tracer_alive = get_process(transfer.tracer_pid).is_some_and(|tarc| {
        let t = tarc.lock();
        t.generation == transfer.tracer_generation
            && !t.teardown_done.load(Ordering::Acquire)
            && !matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
    });
    if tracer_alive {
        let mut restored = false;
        if let Some(orig_arc) = get_process(original_tid) {
            let mut orig = orig_arc.lock();
            if orig.generation == transfer.tracee_generation
                && !orig.teardown_done.load(Ordering::Acquire)
                && !matches!(orig.state, ProcessState::Zombie | ProcessState::Terminated)
                && orig.tracer_pid.is_none()
            {
                orig.tracer_pid = Some(transfer.tracer_pid);
                orig.tracer_generation = transfer.tracer_generation;
                orig.ptrace_privileged_attach = transfer.privileged_attach;
                orig.ptrace_seized = transfer.seized;
                orig.ptrace_options = transfer.options;
                orig.ptrace_syscall_stop = transfer.syscall_stop;
                orig.ptrace_request_stop_sig = transfer.request_stop_sig;
                orig.ptrace_stop_event_code = transfer.stop_event_code;
                orig.ptrace_interrupt_pending = transfer.interrupt_pending;
                orig.ptrace_siginfo = transfer.siginfo;
                orig.ptrace_siginfo_valid = transfer.siginfo_valid;
                orig.ptrace_siginfo_uid_pending = transfer.siginfo_uid_pending;
                restored = true;
            }
        }
        if restored {
            // Post-commit liveness re-check synchronized with tracer exit:
            // if the tracer exited concurrently (after the pre-check and before
            // or during our restore), detach here and honor `PTRACE_O_EXITKILL`.
            let tracer_still_alive = get_process(transfer.tracer_pid).is_some_and(|tarc| {
                let t = tarc.lock();
                t.generation == transfer.tracer_generation
                    && !t.teardown_done.load(Ordering::Acquire)
                    && !matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
            });
            if !tracer_still_alive {
                let mut fatal = FatalExitPost::None;
                if let Some(orig_arc) = get_process(original_tid) {
                    let mut orig = orig_arc.lock();
                    if orig.generation == transfer.tracee_generation
                        && orig.tracer_pid == Some(transfer.tracer_pid)
                        && orig.tracer_generation == transfer.tracer_generation
                    {
                        orig.tracer_pid = None;
                        orig.tracer_generation = 0;
                        orig.ptrace_privileged_attach = false;
                        orig.ptrace_seized = false;
                        orig.ptrace_options = 0;
                        orig.ptrace_syscall_stop = false;
                        orig.ptrace_request_stop_sig = 0;
                        orig.ptrace_stop_event_code = 0;
                        orig.ptrace_in_group_stop = false;
                        orig.ptrace_in_signal_stop = false;
                        orig.ptrace_listening = false;
                        orig.ptrace_interrupt_pending = false;
                        orig.ptrace_group_stop_sig = 0;
                        orig.ptrace_siginfo_valid = false;
                        orig.ptrace_siginfo_uid_pending = false;
                        dec_active_ptrace_count();
                        if (transfer.options & PTRACE_O_EXITKILL_BIT) != 0
                            && !orig.teardown_done.load(Ordering::Acquire)
                            && !matches!(
                                orig.state,
                                ProcessState::Zombie | ProcessState::Terminated
                            )
                        {
                            orig.group_fatal = true;
                            orig.term_sig = crate::signal::Signal::SIGKILL.as_u8();
                            fatal =
                                request_process_exit_locked(&mut orig, 128 + 9, crate::get_ticks());
                        }
                    }
                }
                let _ = finish_process_exit_request(fatal);
            }
            bump_syscall_slow_event_seq();
            return;
        }
    }
    // Original thread or tracer is no longer eligible: release the single
    // attachment count owned by this transfer, and honor `PTRACE_O_EXITKILL`
    // if the tracer already exited while the original tracee is still alive.
    if let Some(tarc) = get_process(transfer.tracer_pid) {
        let mut t = tarc.lock();
        if t.generation == transfer.tracer_generation && !t.teardown_done.load(Ordering::Acquire) {
            t.ptrace_attached_count = t.ptrace_attached_count.saturating_sub(1);
        }
    }
    dec_active_ptrace_count();
    if !tracer_alive && (transfer.options & PTRACE_O_EXITKILL_BIT) != 0 {
        let mut fatal = FatalExitPost::None;
        if let Some(orig_arc) = get_process(original_tid) {
            let mut orig = orig_arc.lock();
            if orig.generation == transfer.tracee_generation
                && !orig.teardown_done.load(Ordering::Acquire)
                && !matches!(orig.state, ProcessState::Zombie | ProcessState::Terminated)
            {
                orig.group_fatal = true;
                orig.term_sig = crate::signal::Signal::SIGKILL.as_u8();
                fatal = request_process_exit_locked(&mut orig, 128 + 9, crate::get_ticks());
            }
        }
        let _ = finish_process_exit_request(fatal);
    }
}

/// Drop a handoff that will not run, giving back the fd-table owner count it
/// holds. `holder` is any live task of the group (its capability table and
/// cgroup are the group's); the extracted descriptors drop after its lock.
pub fn discard_exec_handoff(holder: &ProcessArc, mut handoff: Box<ExecHandoff>) {
    if let Some(files) = handoff.thread.files.as_ref() {
        give_back_files_owner(holder, files);
    }
    let former_tid = handoff.thread.exec_former_tid;
    if let Some(transfer) = handoff.thread.ptrace_transfer.take() {
        restore_or_release_ptrace_transfer(former_tid, transfer);
    }
    drop(handoff);
}

/// Give back one owner count of `files` that was taken for `holder`'s group;
/// a last owner closes the table, its descriptors dropping after the lock.
pub fn give_back_files_owner(holder: &ProcessArc, files: &Arc<FilesTable>) {
    let released = {
        let proc = holder.lock();
        release_files_owner_locked(&proc, files)
    };
    drop(released);
}

/// Why `publish_exec_handoff` refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffRefusal {
    /// `exit_group` or a group-fatal exit is under way.
    GroupExiting,
    /// The leader is gone, a zombie, already exiting, or about to be killed.
    LeaderGone,
}

/// Make a parked leader runnable for its handoff and clear a job-control stop,
/// the way a fatal post does (the exec'ing thread was running, so the process
/// it becomes is not stopped). Caller holds `proc`'s guard.
fn ready_for_exec_handoff_locked(proc: &mut Process, now_tick: u64) -> FatalExitPost {
    let actively_running = proc.on_cpu.load(Ordering::Acquire)
        && matches!(proc.state, ProcessState::Running | ProcessState::Ready);
    let needs_ready = proc.state != ProcessState::Provisioning
        && !actively_running
        && proc.state != ProcessState::Ready;
    let transitioned = needs_ready || (proc.state == ProcessState::Ready && proc.stopped);
    if transitioned {
        proc.enter_ready_at(now_tick);
    }
    clear_stopped_locked(proc);
    if let Some(queue) = crate::steal_hint::hint().queue_cpu(proc.pid) {
        if !transitioned {
            crate::wait_kick::note_ready_on(queue);
        }
        FatalExitPost::Kick
    } else {
        FatalExitPost::Broadcast
    }
}

/// Lift a job-control stop. A stop is part of what keeps a queued task from
/// being dispatched, so lifting one is a publication (C3, `steal_hint`).
/// Caller holds `proc`'s guard.
#[inline]
fn clear_stopped_locked(proc: &mut Process) {
    if core::mem::replace(&mut proc.stopped, false) {
        note_publication(proc.pid);
    }
}

/// True when `leader` can accept a handoff from a member of `group`.
fn leader_accepts_exec_handoff(
    leader: &Process,
    leader_pid: ProcessId,
    group: &Arc<ThreadGroup>,
) -> bool {
    Arc::ptr_eq(&leader.thread_group, group)
        && leader.tgid == leader_pid
        && leader.group_live
        && !matches!(
            leader.state,
            ProcessState::Zombie | ProcessState::Terminated
        )
        && !leader.pending_kill.load(Ordering::Acquire)
        && leader.exec_handoff.is_none()
}

/// GAP-5 exec step 2, the point of no return. Under `PROCESS_TABLE`: store
/// `handoff` in the leader's PCB and wake it, then post a fatal exit to every
/// other member except the leader and `caller_pid`. `exit_group` publishes
/// `exiting` before its own scan takes this lock, so either it is seen here
/// (refused) or its scan comes later and ends the leader too.
pub fn publish_exec_handoff(
    caller_pid: ProcessId,
    leader_pid: ProcessId,
    group: &Arc<ThreadGroup>,
    handoff: Box<ExecHandoff>,
    exit_code: i32,
) -> Result<ProcessArc, (Box<ExecHandoff>, HandoffRefusal)> {
    let table = PROCESS_TABLE.lock();
    if group.exiting.load(Ordering::Acquire) {
        return Err((handoff, HandoffRefusal::GroupExiting));
    }
    let Some(leader_arc) = table.get(leader_pid).and_then(Option::as_ref).cloned() else {
        return Err((handoff, HandoffRefusal::LeaderGone));
    };
    let now_tick = crate::get_ticks();
    let mut post = {
        let mut leader = leader_arc.lock();
        if !leader_accepts_exec_handoff(&leader, leader_pid, group) {
            drop(leader);
            return Err((handoff, HandoffRefusal::LeaderGone));
        }
        leader.exec_handoff = Some(handoff);
        bump_syscall_slow_event_seq();
        // lint-fetch-add: allow (at most one pending handoff per group)
        EXEC_HANDOFFS_PENDING.fetch_add(1, Ordering::AcqRel);
        ready_for_exec_handoff_locked(&mut leader, now_tick)
    };
    for (pid, slot) in table.iter().enumerate() {
        if pid == caller_pid || pid == leader_pid {
            continue;
        }
        if let Some(proc_arc) = slot {
            let mut proc = proc_arc.lock();
            if Arc::ptr_eq(&proc.thread_group, group)
                && !matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
            {
                post = post.merge(request_process_exit_locked(&mut proc, exit_code, now_tick));
            }
        }
    }
    // RF178-35: never send an IPI while PROCESS_TABLE or a PCB is held.
    drop(table);
    let _ = finish_process_exit_request(post);
    Ok(leader_arc)
}

/// State of a published handoff, seen by the thread that published it.
#[derive(Debug)]
pub enum HandoffPoll {
    Pending,
    /// The leader took it.
    Taken,
    /// The leader is exiting or gone. The handoff comes back to the caller
    /// unless the leader's exit already discarded it.
    Abandoned(Option<Box<ExecHandoff>>),
}

/// Checked in this order because a leader's exit discards a handoff it never
/// took: an empty slot means "taken" only while the leader is live. (A leader
/// that took the handoff and then died also reads as abandoned; its death ends
/// the caller as well, so the caller never acts on it.)
pub fn poll_exec_handoff(leader: &ProcessArc) -> HandoffPoll {
    let mut proc = leader.lock();
    if !proc.group_live || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
        return HandoffPoll::Abandoned(take_handoff_locked(&mut proc));
    }
    if proc.exec_handoff.is_none() {
        return HandoffPoll::Taken;
    }
    HandoffPoll::Pending
}

/// The parts of a handoff the leader's exec consumes, after its thread state
/// has been installed.
pub struct TakenExecHandoff {
    pub elf_data: crate::elf_loader::ExecImage,
    pub argv: Vec<Vec<u8>>,
    pub envp: Vec<Vec<u8>>,
    pub execfn: Vec<u8>,
    /// N4: Pre-admitted VFS-resolved canonical `/proc/[pid]/exe` path
    /// (`None` for anonymous `sys_spawn_image`).
    pub exe_path: Option<PreparedExePath>,
    /// The exec'ing thread's staging admission; drop after the exec.
    pub peak: Option<mm::TransientPeakGuard>,
    /// Former global TID of the exec'ing non-leader thread (for `PTRACE_EVENT_EXEC`).
    pub exec_former_tid: ProcessId,
    /// Pre-translated former TID in the tracer's PID namespace (captured before `T` exited).
    pub exec_former_tid_in_tracer_ns: Option<ProcessId>,
}

/// Take the leader's pending handoff and install T's thread state (design
/// step 5). Old handles are dropped, and an fd table this leader was the last
/// owner of is closed, after the PCB lock is released.
pub fn take_exec_handoff(process: &ProcessArc) -> Option<TakenExecHandoff> {
    let (
        taken,
        released_fds,
        old_files,
        old_fs,
        old_seccomp,
        old_pledge,
        old_pid_ns,
        kick,
        incoming_ptrace,
    ) = {
        let mut proc = process.lock();
        let handoff = take_handoff_locked(&mut proc)?;
        let ExecHandoff {
            elf_data,
            argv,
            envp,
            execfn,
            exe_path,
            thread,
            peak,
            ..
        } = *handoff;
        proc.blocked = thread.blocked;
        // GAP-5 G7 (review D3): group signals the leader claimed but had not
        // delivered go back to the group before its own set is replaced, so
        // the new image still receives them.
        let _ = proc.return_claimed_signals(u64::MAX);
        proc.pending_signals.replace_bits(thread.pending);
        proc.rlimits = thread.rlimits;
        let kick = proc.allowed_cpus != thread.allowed_cpus;
        proc.allowed_cpus = thread.allowed_cpus;
        if kick {
            // C3: a CPU the old mask excluded may have to steal this task.
            note_publication(proc.pid);
        }
        let old_seccomp = core::mem::replace(&mut proc.seccomp_state, thread.seccomp_state);
        // Strictly newer than either task's, so no saved snapshot of L's old
        // state can match the installed one.
        proc.seccomp_generation = proc
            .seccomp_generation
            .max(thread.seccomp_generation)
            .wrapping_add(1);
        let old_pledge = core::mem::replace(&mut proc.pledge_state, thread.pledge_state);
        proc.spec_ctrl_flags
            .store(thread.spec_ctrl_flags, Ordering::Release);
        proc.sync_seccomp_or_pledge_flag();
        if current_pid() == Some(proc.pid) {
            apply_current_task_spec_ctrl(proc.spec_ctrl_flags.load(Ordering::Acquire));
        }
        let old_pid_ns =
            core::mem::replace(&mut proc.pid_ns_for_children, thread.pid_ns_for_children);
        let (released_fds, old_files) = match thread.files {
            Some(files) => {
                // The handoff's owner count becomes L's.
                let old = core::mem::replace(&mut proc.files, files);
                let released = release_files_owner_locked(&proc, &old);
                (released, Some(old))
            }
            None => (AdmittedMap::new(HeapClass::CoreProcess), None),
        };
        let old_fs = thread.fs.map(|fs| {
            let prev = core::mem::replace(&mut proc.fs, fs);
            bump_fs_ctx_mutation_seq();
            prev
        });
        (
            TakenExecHandoff {
                elf_data,
                argv,
                envp,
                execfn,
                exe_path,
                peak,
                exec_former_tid: thread.exec_former_tid,
                exec_former_tid_in_tracer_ns: thread.exec_former_tid_in_tracer_ns,
            },
            released_fds,
            old_files,
            old_fs,
            old_seccomp,
            old_pledge,
            old_pid_ns,
            kick,
            thread.ptrace_transfer,
        )
    };
    // R154-3: descriptors and handles drop with no PCB lock held.
    drop(released_fds);
    drop(old_files);
    drop(old_fs);
    drop(old_seccomp);
    drop(old_pledge);
    drop(old_pid_ns);
    // Wave 4: Install the exec'ing non-leader's tracing relationship onto the
    // leader (matching Linux `de_thread`), validating tracer liveness outside
    // the leader PCB lock and releasing any replaced attachment count cleanly.
    if let Some(transfer) = incoming_ptrace {
        let tracer_alive = get_process(transfer.tracer_pid).is_some_and(|tarc| {
            let t = tarc.lock();
            t.generation == transfer.tracer_generation
                && !t.teardown_done.load(Ordering::Acquire)
                && !matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
        });
        if tracer_alive {
            let mut release_old_tracer: Option<(ProcessId, u64)> = None;
            {
                let mut proc = process.lock();
                if let Some(old_tpid) = proc.tracer_pid {
                    let old_tgen = proc.tracer_generation;
                    if old_tpid == transfer.tracer_pid && old_tgen == transfer.tracer_generation {
                        // Same tracer was attached to both leader and non-leader:
                        // keep one attachment and preserve the exec'ing thread's
                        // per-thread tracing mode, options, and pending interrupt
                        // stop state (Linux `de_thread`).
                        proc.ptrace_privileged_attach = transfer.privileged_attach;
                        proc.ptrace_seized = transfer.seized;
                        proc.ptrace_options = transfer.options;
                        proc.ptrace_syscall_stop = transfer.syscall_stop;
                        proc.ptrace_request_stop_sig = transfer.request_stop_sig;
                        proc.ptrace_stop_event_code = transfer.stop_event_code;
                        proc.ptrace_interrupt_pending = transfer.interrupt_pending;
                        proc.ptrace_siginfo = transfer.siginfo;
                        proc.ptrace_siginfo_valid = transfer.siginfo_valid;
                        proc.ptrace_siginfo_uid_pending = transfer.siginfo_uid_pending;
                        proc.ptrace_in_group_stop = false;
                        proc.ptrace_in_signal_stop = false;
                        proc.ptrace_listening = false;
                        proc.ptrace_group_stop_sig = 0;
                        release_old_tracer =
                            Some((transfer.tracer_pid, transfer.tracer_generation));
                    } else {
                        // Different tracer on leader: non-leader's tracer takes over.
                        proc.tracer_pid = Some(transfer.tracer_pid);
                        proc.tracer_generation = transfer.tracer_generation;
                        proc.ptrace_privileged_attach = transfer.privileged_attach;
                        proc.ptrace_seized = transfer.seized;
                        proc.ptrace_options = transfer.options;
                        proc.ptrace_syscall_stop = transfer.syscall_stop;
                        proc.ptrace_request_stop_sig = transfer.request_stop_sig;
                        proc.ptrace_stop_event_code = transfer.stop_event_code;
                        proc.ptrace_interrupt_pending = transfer.interrupt_pending;
                        proc.ptrace_siginfo = transfer.siginfo;
                        proc.ptrace_siginfo_valid = transfer.siginfo_valid;
                        proc.ptrace_siginfo_uid_pending = transfer.siginfo_uid_pending;
                        proc.ptrace_in_group_stop = false;
                        proc.ptrace_in_signal_stop = false;
                        proc.ptrace_listening = false;
                        proc.ptrace_group_stop_sig = 0;
                        release_old_tracer = Some((old_tpid, old_tgen));
                    }
                } else {
                    proc.tracer_pid = Some(transfer.tracer_pid);
                    proc.tracer_generation = transfer.tracer_generation;
                    proc.ptrace_privileged_attach = transfer.privileged_attach;
                    proc.ptrace_seized = transfer.seized;
                    proc.ptrace_options = transfer.options;
                    proc.ptrace_syscall_stop = transfer.syscall_stop;
                    proc.ptrace_request_stop_sig = transfer.request_stop_sig;
                    proc.ptrace_stop_event_code = transfer.stop_event_code;
                    proc.ptrace_interrupt_pending = transfer.interrupt_pending;
                    proc.ptrace_siginfo = transfer.siginfo;
                    proc.ptrace_siginfo_valid = transfer.siginfo_valid;
                    proc.ptrace_siginfo_uid_pending = transfer.siginfo_uid_pending;
                    proc.ptrace_in_group_stop = false;
                    proc.ptrace_in_signal_stop = false;
                    proc.ptrace_listening = false;
                    proc.ptrace_group_stop_sig = 0;
                }
            }
            if let Some((rel_pid, rel_gen)) = release_old_tracer {
                if let Some(tarc) = get_process(rel_pid) {
                    let mut t = tarc.lock();
                    if t.generation == rel_gen && !t.teardown_done.load(Ordering::Acquire) {
                        t.ptrace_attached_count = t.ptrace_attached_count.saturating_sub(1);
                    }
                }
                dec_active_ptrace_count();
            }
            // Post-commit liveness re-check in case tracer exited concurrently.
            let tracer_still_alive = get_process(transfer.tracer_pid).is_some_and(|tarc| {
                let t = tarc.lock();
                t.generation == transfer.tracer_generation
                    && !t.teardown_done.load(Ordering::Acquire)
                    && !matches!(t.state, ProcessState::Zombie | ProcessState::Terminated)
            });
            if !tracer_still_alive {
                let mut fatal = FatalExitPost::None;
                {
                    let mut proc = process.lock();
                    if proc.tracer_pid == Some(transfer.tracer_pid)
                        && proc.tracer_generation == transfer.tracer_generation
                    {
                        proc.tracer_pid = None;
                        proc.tracer_generation = 0;
                        proc.ptrace_privileged_attach = false;
                        proc.ptrace_seized = false;
                        proc.ptrace_options = 0;
                        proc.ptrace_syscall_stop = false;
                        proc.ptrace_request_stop_sig = 0;
                        proc.ptrace_stop_event_code = 0;
                        proc.ptrace_eventmsg = 0;
                        proc.ptrace_interrupt_pending = false;
                        proc.ptrace_siginfo_valid = false;
                        proc.ptrace_siginfo_uid_pending = false;
                        dec_active_ptrace_count();
                        if (transfer.options & PTRACE_O_EXITKILL_BIT) != 0 {
                            proc.group_fatal = true;
                            proc.term_sig = crate::signal::Signal::SIGKILL.as_u8();
                            fatal =
                                request_process_exit_locked(&mut proc, 128 + 9, crate::get_ticks());
                        }
                    }
                }
                let _ = finish_process_exit_request(fatal);
            }
            bump_syscall_slow_event_seq();
        } else {
            dec_active_ptrace_count();
            if (transfer.options & PTRACE_O_EXITKILL_BIT) != 0 {
                let fatal = {
                    let mut proc = process.lock();
                    proc.group_fatal = true;
                    proc.term_sig = crate::signal::Signal::SIGKILL.as_u8();
                    request_process_exit_locked(&mut proc, 128 + 9, crate::get_ticks())
                };
                let _ = finish_process_exit_request(fatal);
            }
        }
    }
    if kick {
        let _ = crate::signal::kernel_kick_reschedule();
    }
    Some(taken)
}

/// What a syscall safe point must do for the current task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyscallSafePoint {
    Continue,
    /// A posted fatal exit, consumed; the caller terminates with this code.
    Exit(i32),
    /// Run the exec handed to this leader.
    ExecHandoff,
}

/// Decision shared by both syscall safe points; caller holds `proc`'s guard.
/// A posted fatal exit always wins over a handoff.
pub(crate) fn syscall_safe_point_locked(proc: &mut Process, frame_bound: bool) -> SyscallSafePoint {
    if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
        proc.pending_kill.store(false, Ordering::Relaxed);
        return SyscallSafePoint::Continue;
    }
    if proc.pending_kill.swap(false, Ordering::AcqRel) {
        return SyscallSafePoint::Exit(proc.pending_exit_code.load(Ordering::Acquire));
    }
    if proc.exec_handoff.is_some() && frame_bound {
        SyscallSafePoint::ExecHandoff
    } else {
        SyscallSafePoint::Continue
    }
}

/// Monotonic global invalidation sequence for lock-free syscall entry/exit fast
/// paths. Bumped (`SeqCst`) on every event that can make a running task need
/// the slow syscall entry or return path (signal delivery/posting, `pending_kill`,
/// `exec_handoff`, `exec_in_progress`, thread-group membership change, seccomp/
/// pledge filter install, credentials mutation, `SignalTable` mutation, `rseq`
/// registration, `poll_restore_blocked` stash, or process termination).
///
/// Unmodified during normal syscalls so its cache line stays Shared in every
/// CPU's L1 cache (~1 ns read).
#[repr(align(64))]
struct SyscallSlowEventSeq(AtomicU64);

static SYSCALL_SLOW_EVENT_SEQ: SyscallSlowEventSeq = SyscallSlowEventSeq(AtomicU64::new(1));

/// Advance the global syscall slow-event epoch (`SeqCst`).
#[inline]
pub fn bump_syscall_slow_event_seq() {
    // Monotonic invalidation sequence for lock-free syscall fast paths, never an identity. lint-fetch-add: allow
    SYSCALL_SLOW_EVENT_SEQ.0.fetch_add(1, Ordering::SeqCst);
}

/// Read the current global syscall slow-event epoch (`SeqCst`).
#[inline]
pub fn syscall_slow_event_seq() -> u64 {
    SYSCALL_SLOW_EVENT_SEQ.0.load(Ordering::SeqCst)
}

/// Monotonic global epoch bumped whenever any task's filesystem context
/// (`root`/`cwd`/`umask`), `mount_ns`, `user_ns`, or `SharedCredentials` mutates
/// (or a task terminates). Lets `vfs::OperationContext::revalidate()` prove
/// invariance in one L1 cache load instead of re-locking `Process` + `proc.fs`.
static FS_CTX_MUTATION_SEQ: SyscallSlowEventSeq = SyscallSlowEventSeq(AtomicU64::new(1));

#[inline]
pub fn bump_fs_ctx_mutation_seq() {
    // Monotonic invalidation sequence for VFS OperationContext revalidation, never an identity. lint-fetch-add: allow
    FS_CTX_MUTATION_SEQ.0.fetch_add(1, Ordering::SeqCst);
}

#[inline]
pub fn fs_ctx_mutation_seq() -> u64 {
    FS_CTX_MUTATION_SEQ.0.load(Ordering::SeqCst)
}

/// Explicit allowlist of hot syscalls that CANNOT self-mutate `rseq_addr`,
/// `poll_restore_blocked`, `blocked` signal mask, `sigactions`, `exec_handoff`,
/// `exec_in_progress`, or `thread_group` membership. Any asynchronous or
/// synchronous signal (e.g. `SIGPIPE` on broken pipe/socket) still bumps
/// `SYSCALL_SLOW_EVENT_SEQ`, automatically forcing the slow return tail.
#[inline]
pub fn syscall_clean_tail_eligible(syscall_num: u64) -> bool {
    matches!(
        syscall_num,
        0 | 1       // read, write
        | 2 | 3     // open, close
        | 4 | 5 | 6 // stat, fstat, lstat
        | 7 | 8     // poll, lseek
        | 9 | 10 | 11 | 12 // mmap, mprotect, munmap, brk
        | 17 | 18   // pread64, pwrite64
        | 19 | 20   // readv, writev
        | 21 | 22 | 23 | 24 // access, pipe, select, sched_yield
        | 25 | 28   // mremap, madvise
        | 32 | 33 | 35 | 36 | 37 | 38 // dup, dup2, nanosleep, getitimer, alarm, setitimer
        | 39 | 40   // getpid, sendfile
        | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 | 50 | 51 | 52 | 53 | 54 | 55 // sockets
        | 63        // uname
        | 72 | 73 | 74 | 75 | 76 | 77 | 78 | 79 | 80 | 81 | 82 | 83 | 84 | 85 | 86 | 87 | 88 | 89 | 90 | 91 | 92 | 93 | 94 | 95 // fcntl, flock, fsync..umask
        | 96 | 97 | 98 | 99 | 100 // gettimeofday, getrlimit, getrusage, sysinfo, times
        | 102 | 104 | 107 | 108 | 110 | 111 | 115 | 118 | 120 | 121 | 124 | 125 // uid/gid/groups/resuid/resgid/ppid/pgrp/pgid/sid/capget
        | 127 | 131 // rt_sigpending, sigaltstack
        | 137 | 138 | 140 | 141 | 142 | 143 | 144 | 145 | 146 | 147 | 148 // statfs, fstatfs, priority, sched_*
        | 149 | 150 | 151 | 152 // mlock, munlock, mlockall, munlockall
        | 186       // gettid
        | 201 | 202 | 204 // time, futex, sched_getaffinity
        | 213 | 217 | 218 | 232 | 233 // epoll_create, getdents64, set_tid_address, epoll_wait, epoll_ctl
        | 228 | 229 | 230 // clock_gettime, clock_getres, clock_nanosleep
        | 257 | 260 | 262 | 263 | 264 | 265 | 266 | 267 | 268 | 269 // *at metadata ops
        | 270 | 271 // pselect6, ppoll (sigmask stash bumps SYSCALL_SLOW_EVENT_SEQ)
        | 275 | 276 | 278 | 280 | 282 | 283 | 284 | 285 | 286 | 287 | 288 | 289 | 290 | 291 | 292 | 293 | 295 | 296 // splice, tee, vmsplice, utimensat, signalfd*, timerfd*, eventfd*, fallocate, accept4, epoll_create1, dup3, pipe2, preadv, pwritev
        | 299 | 302 | 307 | 309 | 314 | 315 | 316 | 318 | 319 | 324 | 326 | 327 | 328 | 332 // recvmmsg, prlimit64, sendmmsg, getcpu, sched_setattr, sched_getattr, renameat2, getrandom, memfd_create, membarrier, copy_file_range, preadv2, pwritev2, statx
        | 434 | 436 | 438 | 439 | 441 // pidfd_open, close_range, pidfd_getfd, faccessat2, epoll_pwait2
    )
}

/// Argument-aware clean-tail eligibility: extends `syscall_clean_tail_eligible`
/// to pure read-only queries of `rt_sigaction(act==NULL)`, `rt_sigprocmask(set==NULL)`,
/// and read-only `prctl` queries (`PR_GET_NAME`, `PR_GET_NO_NEW_PRIVS`, `PR_GET_SECCOMP`).
#[inline]
pub fn syscall_clean_tail_eligible_with_args(syscall_num: u64, args: &[u64; 6]) -> bool {
    if syscall_clean_tail_eligible(syscall_num) {
        return true;
    }
    match syscall_num {
        // rt_sigaction(signum, act, oldact, sigsetsize): pure query when act == NULL
        13 => args[1] == 0,
        // rt_sigprocmask(how, set, oldset, sigsetsize): pure query when set == NULL
        14 => args[1] == 0,
        // prctl: pure read-only queries (PR_GET_NAME=16, PR_GET_SECCOMP=21, PR_GET_NO_NEW_PRIVS=39)
        157 => matches!(args[0] as i32, 16 | 21 | 39),
        _ => false,
    }
}

/// Returns true only for syscalls that consume cache line 1 of `SyscallEntryCacheSlot`.
/// All other syscalls (including `getpid`/`gettid`/`getuid`/`clock_gettime`/`read`/`write`)
/// only touch cache line 0 (64 bytes), adding zero extra cache traffic.
#[inline]
fn syscall_needs_extended_entry_cache(syscall_num: u64) -> bool {
    matches!(
        syscall_num,
        4 | 6
            | 13
            | 14
            | 97
            | 99
            | 110
            | 111
            | 118
            | 120
            | 121
            | 124
            | 127
            | 131
            | 140
            | 217
            | 262
            | 302
    )
}

/// Snapshot of extended read-only task metadata validated under `SYSCALL_ENTRY_CACHE`
/// (or captured on a clean single-threaded miss). Every field is invalidated globally
/// via `bump_syscall_slow_event_seq()` whenever its underlying PCB/ThreadGroup/Credentials
/// state mutates.
#[derive(Debug, Clone, Copy)]
pub struct SyscallEntryFastCache {
    pub suid: u32,
    pub sgid: u32,
    /// Namespace-local parent PID (`u32::MAX` sentinel = uncached, fall back to slow path).
    pub ns_ppid: u32,
    /// Namespace-local process group ID (`u32::MAX` sentinel = uncached, fall back to slow path).
    pub ns_pgid: u32,
    /// Namespace-local session ID (`u32::MAX` sentinel = uncached, fall back to slow path).
    pub ns_sid: u32,
    pub blocked: u64,
    pub altstack_sp: u64,
    pub altstack_size: u64,
    pub altstack_flags: u32,
    pub nice: i8,
    /// True iff `!proc.sigactions.was_mutated()` (every disposition is `SigAction::default_action()`).
    pub all_sigactions_dfl: bool,
    /// True iff `proc.user_ns.is_root()` (identity UID/GID mapping for `stat`/`fstat`/`lstat`).
    pub is_root_user_ns: bool,
    pub cgroup_id: u64,
    /// Cached `RLIMIT_NOFILE` `(rlim_cur, rlim_max)` when both `< u32::MAX` (`u32::MAX` = uncached).
    pub rlim_nofile_cur: u32,
    pub rlim_nofile_max: u32,
}

/// 128-byte (2 cache lines, 64-byte aligned) per-CPU seqlock cache for clean
/// single-threaded tasks (no seccomp/pledge filters, no custom signal handlers,
/// no pending signals/kill/rseq/exec_handoff/poll_restore_blocked).
///
/// Cache line 0 holds core identity & credentials (read on every syscall).
/// Cache line 1 holds extended read-only query fields (read ONLY for the
/// specific syscalls in `syscall_needs_extended_entry_cache`).
///
/// Writers run ONLY on the owning CPU under `interrupts::without_interrupts`
/// (on a cache miss), so two writers can never race. Readers perform a lock-free
/// seqlock snapshot with zero `cli`, zero `lock` RMWs, and zero writes, and
/// validate both `pid == cached_pid` and `event_seq == SYSCALL_SLOW_EVENT_SEQ`.
#[repr(align(64))]
struct SyscallEntryCacheSlot {
    // Cache line 0 (64 bytes)
    seq: AtomicU64,
    event_seq: AtomicU64,
    pid: AtomicU64,
    tgid: AtomicU64,
    ns_tgid: AtomicU64,
    ns_tid: AtomicU64,
    uid_gid: AtomicU64,
    euid_egid: AtomicU64,
    // Cache line 1 (64 bytes)
    suid_sgid: AtomicU64,
    ns_ppid_pgid: AtomicU64,
    blocked: AtomicU64,
    altstack_sp: AtomicU64,
    altstack_size: AtomicU64,
    meta_flags: AtomicU64,
    cgroup_id: AtomicU64,
    rlim_nofile_packed: AtomicU64,
}

const _: () = assert!(core::mem::size_of::<SyscallEntryCacheSlot>() == 128);

impl SyscallEntryCacheSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            event_seq: AtomicU64::new(0),
            pid: AtomicU64::new(u64::MAX),
            tgid: AtomicU64::new(0),
            ns_tgid: AtomicU64::new(0),
            ns_tid: AtomicU64::new(0),
            uid_gid: AtomicU64::new(0),
            euid_egid: AtomicU64::new(0),
            suid_sgid: AtomicU64::new(0),
            ns_ppid_pgid: AtomicU64::new(u64::MAX),
            blocked: AtomicU64::new(0),
            altstack_sp: AtomicU64::new(0),
            altstack_size: AtomicU64::new(0),
            meta_flags: AtomicU64::new(0),
            cgroup_id: AtomicU64::new(0),
            rlim_nofile_packed: AtomicU64::new(u64::MAX),
        }
    }
}

static SYSCALL_ENTRY_CACHE: [SyscallEntryCacheSlot; cpu_local::MAX_CPUS] =
    [const { SyscallEntryCacheSlot::new() }; cpu_local::MAX_CPUS];

const NS_SID_PACKED_SENTINEL: u64 = 0x3f_ffff;

#[inline]
fn pack_meta_flags(
    altstack_flags: u32,
    nice: i8,
    all_sigactions_dfl: bool,
    is_root_user_ns: bool,
    ns_sid: u32,
) -> u64 {
    let packed_sid = if (ns_sid as u64) < NS_SID_PACKED_SENTINEL {
        ns_sid as u64
    } else {
        NS_SID_PACKED_SENTINEL
    };
    (altstack_flags as u64)
        | (((nice as u8) as u64) << 32)
        | ((all_sigactions_dfl as u64) << 40)
        | ((is_root_user_ns as u64) << 41)
        | (packed_sid << 42)
}

#[inline]
fn unpack_meta_flags(packed: u64) -> (u32, i8, bool, bool, u32) {
    let altstack_flags = packed as u32;
    let nice = ((packed >> 32) as u8) as i8;
    let all_sigactions_dfl = ((packed >> 40) & 1) != 0;
    let is_root_user_ns = ((packed >> 41) & 1) != 0;
    let raw_sid = (packed >> 42) & NS_SID_PACKED_SENTINEL;
    let ns_sid = if raw_sid == NS_SID_PACKED_SENTINEL {
        u32::MAX
    } else {
        raw_sid as u32
    };
    (
        altstack_flags,
        nice,
        all_sigactions_dfl,
        is_root_user_ns,
        ns_sid,
    )
}

#[cfg(target_os = "none")]
#[inline]
fn try_read_syscall_entry_cache(
    pid: ProcessId,
    syscall_num: u64,
    args: &[u64; 6],
) -> Option<SyscallEntryState> {
    let cpu = cpu_local::current_cpu_id();
    let slot = SYSCALL_ENTRY_CACHE.get(cpu)?;
    let current_event_seq = syscall_slow_event_seq();
    let s1 = slot.seq.load(Ordering::Acquire);
    if (s1 & 1) != 0 {
        return None;
    }
    let cached_event_seq = slot.event_seq.load(Ordering::Relaxed);
    let cached_pid = slot.pid.load(Ordering::Relaxed);
    if cached_event_seq != current_event_seq || cached_pid != pid as u64 {
        return None;
    }
    let cached_tgid = slot.tgid.load(Ordering::Relaxed);
    let cached_ns_tgid = slot.ns_tgid.load(Ordering::Relaxed);
    let cached_ns_tid = slot.ns_tid.load(Ordering::Relaxed);
    let uid_gid = slot.uid_gid.load(Ordering::Relaxed);
    let euid_egid = slot.euid_egid.load(Ordering::Relaxed);

    let fast_cache = if syscall_needs_extended_entry_cache(syscall_num) {
        let suid_sgid = slot.suid_sgid.load(Ordering::Relaxed);
        let ns_ppid_pgid = slot.ns_ppid_pgid.load(Ordering::Relaxed);
        let blocked = slot.blocked.load(Ordering::Relaxed);
        let altstack_sp = slot.altstack_sp.load(Ordering::Relaxed);
        let altstack_size = slot.altstack_size.load(Ordering::Relaxed);
        let meta_flags = slot.meta_flags.load(Ordering::Relaxed);
        let cgroup_id = slot.cgroup_id.load(Ordering::Relaxed);
        let rlim_nofile_packed = slot.rlim_nofile_packed.load(Ordering::Relaxed);
        let (altstack_flags, nice, all_sigactions_dfl, is_root_user_ns, ns_sid) =
            unpack_meta_flags(meta_flags);
        Some(SyscallEntryFastCache {
            suid: suid_sgid as u32,
            sgid: (suid_sgid >> 32) as u32,
            ns_ppid: ns_ppid_pgid as u32,
            ns_pgid: (ns_ppid_pgid >> 32) as u32,
            ns_sid,
            blocked,
            altstack_sp,
            altstack_size,
            altstack_flags,
            nice,
            all_sigactions_dfl,
            is_root_user_ns,
            cgroup_id,
            rlim_nofile_cur: rlim_nofile_packed as u32,
            rlim_nofile_max: (rlim_nofile_packed >> 32) as u32,
        })
    } else {
        None
    };

    // Seqlock reader closing barrier: prevents preceding Relaxed payload loads
    // from sinking past the closing `seq` validation load in LLVM or hardware.
    core::sync::atomic::fence(Ordering::Acquire);
    core::sync::atomic::compiler_fence(Ordering::SeqCst);
    if slot.seq.load(Ordering::Relaxed) != s1 {
        return None;
    }
    let fast_ns_id = if syscall_num == 39 {
        if cached_ns_tgid == 0 {
            return None;
        }
        Some(Ok(cached_ns_tgid as usize))
    } else if syscall_num == 186 {
        if cached_ns_tid == 0 {
            return None;
        }
        Some(Ok(cached_ns_tid as usize))
    } else {
        None
    };
    Some(SyscallEntryState::Ready {
        proc_arc: None,
        exec_handoff: false,
        verdict: SeccompVerdict::allow(),
        tgid: cached_tgid as ProcessId,
        creds: Some(CredentialIds {
            uid: uid_gid as u32,
            gid: (uid_gid >> 32) as u32,
            euid: euid_egid as u32,
            egid: (euid_egid >> 32) as u32,
        }),
        fast_ns_id,
        fast_cache,
        fast_clean_tail: syscall_clean_tail_eligible_with_args(syscall_num, args),
        entry_event_seq: current_event_seq,
        is_traced: false,
    })
}

#[cfg(target_os = "none")]
#[inline]
fn populate_syscall_entry_cache(
    event_seq: u64,
    pid: ProcessId,
    tgid: ProcessId,
    ns_tgid: usize,
    ns_tid: usize,
    creds: CredentialIds,
    ext: SyscallEntryFastCache,
) {
    x86_64::instructions::interrupts::without_interrupts(|| {
        let cpu = cpu_local::current_cpu_id();
        if let Some(slot) = SYSCALL_ENTRY_CACHE.get(cpu) {
            let s = slot.seq.load(Ordering::Relaxed);
            // Seqlock writer entry: publish odd version BEFORE any payload store
            // with an explicit Release fence so LLVM cannot hoist subsequent
            // Relaxed payload stores ahead of the odd-seq publication.
            slot.seq.store(s.wrapping_add(1), Ordering::Relaxed);
            core::sync::atomic::fence(Ordering::Release);
            slot.event_seq.store(event_seq, Ordering::Relaxed);
            slot.pid.store(pid as u64, Ordering::Relaxed);
            slot.tgid.store(tgid as u64, Ordering::Relaxed);
            slot.ns_tgid.store(ns_tgid as u64, Ordering::Relaxed);
            slot.ns_tid.store(ns_tid as u64, Ordering::Relaxed);
            slot.uid_gid.store(
                (creds.uid as u64) | ((creds.gid as u64) << 32),
                Ordering::Relaxed,
            );
            slot.euid_egid.store(
                (creds.euid as u64) | ((creds.egid as u64) << 32),
                Ordering::Relaxed,
            );
            slot.suid_sgid.store(
                (ext.suid as u64) | ((ext.sgid as u64) << 32),
                Ordering::Relaxed,
            );
            slot.ns_ppid_pgid.store(
                (ext.ns_ppid as u64) | ((ext.ns_pgid as u64) << 32),
                Ordering::Relaxed,
            );
            slot.blocked.store(ext.blocked, Ordering::Relaxed);
            slot.altstack_sp.store(ext.altstack_sp, Ordering::Relaxed);
            slot.altstack_size
                .store(ext.altstack_size, Ordering::Relaxed);
            slot.meta_flags.store(
                pack_meta_flags(
                    ext.altstack_flags,
                    ext.nice,
                    ext.all_sigactions_dfl,
                    ext.is_root_user_ns,
                    ext.ns_sid,
                ),
                Ordering::Relaxed,
            );
            slot.cgroup_id.store(ext.cgroup_id, Ordering::Relaxed);
            slot.rlim_nofile_packed.store(
                (ext.rlim_nofile_cur as u64) | ((ext.rlim_nofile_max as u64) << 32),
                Ordering::Relaxed,
            );
            slot.seq.store(s.wrapping_add(2), Ordering::Release);
        }
    });
}

/// Issue #109 §4.1: Consolidated syscall-entry snapshot captured under one
/// `PROCESS_TABLE` + `PCB` lock instead of 4 separate lock acquisitions
/// (`syscall_entry_safe_point` + `evaluate_seccomp` + `current_credentials` +
/// `current_tgid`, plus read-only `getpid`/`gettid`).
pub enum SyscallEntryState {
    /// No process-table entry found for `pid` (fail closed like `evaluate_seccomp`).
    MissingProcess,
    /// A posted fatal exit was consumed; caller must terminate with this code.
    Exit(i32),
    /// Entry checks completed; caller proceeds with seccomp verdict + LSM ctx
    /// and reuses `proc_arc` across syscall dispatch and return tail without
    /// re-acquiring the global `PROCESS_TABLE` lock.
    Ready {
        proc_arc: Option<ProcessArc>,
        exec_handoff: bool,
        verdict: SeccompVerdict,
        tgid: ProcessId,
        creds: Option<CredentialIds>,
        /// Pre-resolved namespace ID for `sys_getpid` (39) or `sys_gettid` (186):
        /// `Some(Ok(id))` or `Some(Err(()))` (EFAULT on missing ns translation).
        fast_ns_id: Option<Result<usize, ()>>,
        /// Extended read-only task metadata snapshot for clean single-threaded tasks
        /// (populated only when `syscall_needs_extended_entry_cache(syscall_num)`).
        fast_cache: Option<SyscallEntryFastCache>,
        /// True for clean single-threaded allowlisted syscalls when entry
        /// verified no pending kill, no exec handoff, no deliverable signal,
        /// no rseq, and no deferred poll sigmask restore — allowing
        /// `finish_syscall_tail` to skip the second PCB lock whenever
        /// `SYSCALL_SLOW_EVENT_SEQ` remains equal to `entry_event_seq`.
        fast_clean_tail: bool,
        /// Global `SYSCALL_SLOW_EVENT_SEQ` snapshot paired with `fast_clean_tail`.
        entry_event_seq: u64,
        /// True iff this specific task currently has a ptrace tracer attached,
        /// keeping unrelated tasks on the lock-free per-CPU entry fast path.
        is_traced: bool,
    },
}

impl core::fmt::Debug for SyscallEntryState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MissingProcess => f.write_str("MissingProcess"),
            Self::Exit(code) => f.debug_tuple("Exit").field(code).finish(),
            Self::Ready {
                proc_arc: _,
                exec_handoff,
                verdict,
                tgid,
                creds,
                fast_ns_id,
                fast_cache,
                fast_clean_tail,
                entry_event_seq,
                is_traced,
            } => f
                .debug_struct("Ready")
                .field("exec_handoff", exec_handoff)
                .field("verdict", verdict)
                .field("tgid", tgid)
                .field("creds", creds)
                .field("fast_ns_id", fast_ns_id)
                .field("fast_cache", fast_cache)
                .field("fast_clean_tail", fast_clean_tail)
                .field("entry_event_seq", entry_event_seq)
                .field("is_traced", is_traced)
                .finish(),
        }
    }
}

/// Compact fast-path cache snapshot for pure read-only leaf syscalls.
/// Avoids materializing or copying the 184-byte `SyscallEntryState` enum on the
/// hottest syscalls while validating the exact same per-CPU seqlock + `SYSCALL_SLOW_EVENT_SEQ`.
#[derive(Clone, Copy)]
pub struct FastLeafHit {
    pub event_seq: u64,
    pub ns_tgid: u64,
    pub ns_tid: u64,
    pub uid_gid: u64,
    pub euid_egid: u64,
    pub suid_sgid: u64,
    pub ns_ppid_pgid: u64,
    pub blocked: u64,
    pub altstack_sp: u64,
    pub altstack_size: u64,
    pub meta_flags: u64,
    pub cgroup_id: u64,
    pub rlim_nofile_packed: u64,
}

impl FastLeafHit {
    #[inline(always)]
    pub fn creds(&self) -> CredentialIds {
        CredentialIds {
            uid: self.uid_gid as u32,
            gid: (self.uid_gid >> 32) as u32,
            euid: self.euid_egid as u32,
            egid: (self.euid_egid >> 32) as u32,
        }
    }
    #[inline(always)]
    pub fn ns_ppid(&self) -> u32 {
        self.ns_ppid_pgid as u32
    }
    #[inline(always)]
    pub fn ns_pgid(&self) -> u32 {
        (self.ns_ppid_pgid >> 32) as u32
    }
    #[inline(always)]
    pub fn ns_sid(&self) -> u32 {
        let (_, _, _, _, ns_sid) = unpack_meta_flags(self.meta_flags);
        ns_sid
    }
    #[inline(always)]
    pub fn nice(&self) -> i8 {
        let (_, nice, _, _, _) = unpack_meta_flags(self.meta_flags);
        nice
    }
    #[inline(always)]
    pub fn to_ext_cache(&self) -> SyscallEntryFastCache {
        let (altstack_flags, nice, all_sigactions_dfl, is_root_user_ns, ns_sid) =
            unpack_meta_flags(self.meta_flags);
        SyscallEntryFastCache {
            suid: self.suid_sgid as u32,
            sgid: (self.suid_sgid >> 32) as u32,
            ns_ppid: self.ns_ppid_pgid as u32,
            ns_pgid: (self.ns_ppid_pgid >> 32) as u32,
            ns_sid,
            blocked: self.blocked,
            altstack_sp: self.altstack_sp,
            altstack_size: self.altstack_size,
            altstack_flags,
            nice,
            all_sigactions_dfl,
            is_root_user_ns,
            cgroup_id: self.cgroup_id,
            rlim_nofile_cur: self.rlim_nofile_packed as u32,
            rlim_nofile_max: (self.rlim_nofile_packed >> 32) as u32,
        }
    }
}

/// Lock-free per-CPU seqlock read for ultra-hot pure leaf syscalls.
/// Only touches cache line 0 unless `need_line1` is true.
#[inline(always)]
pub fn try_read_fast_leaf_cache(pid: ProcessId, need_line1: bool) -> Option<FastLeafHit> {
    #[cfg(target_os = "none")]
    {
        let cpu = cpu_local::current_cpu_id();
        let slot = SYSCALL_ENTRY_CACHE.get(cpu)?;
        let current_event_seq = syscall_slow_event_seq();
        let s1 = slot.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            return None;
        }
        if slot.event_seq.load(Ordering::Relaxed) != current_event_seq
            || slot.pid.load(Ordering::Relaxed) != pid as u64
        {
            return None;
        }
        let ns_tgid = slot.ns_tgid.load(Ordering::Relaxed);
        let ns_tid = slot.ns_tid.load(Ordering::Relaxed);
        let uid_gid = slot.uid_gid.load(Ordering::Relaxed);
        let euid_egid = slot.euid_egid.load(Ordering::Relaxed);
        let (
            suid_sgid,
            ns_ppid_pgid,
            blocked,
            altstack_sp,
            altstack_size,
            meta_flags,
            cgroup_id,
            rlim_nofile_packed,
        ) = if need_line1 {
            (
                slot.suid_sgid.load(Ordering::Relaxed),
                slot.ns_ppid_pgid.load(Ordering::Relaxed),
                slot.blocked.load(Ordering::Relaxed),
                slot.altstack_sp.load(Ordering::Relaxed),
                slot.altstack_size.load(Ordering::Relaxed),
                slot.meta_flags.load(Ordering::Relaxed),
                slot.cgroup_id.load(Ordering::Relaxed),
                slot.rlim_nofile_packed.load(Ordering::Relaxed),
            )
        } else {
            (0, u64::MAX, 0, 0, 0, 0, 0, u64::MAX)
        };
        core::sync::atomic::fence(Ordering::Acquire);
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
        if slot.seq.load(Ordering::Relaxed) != s1 {
            return None;
        }
        Some(FastLeafHit {
            event_seq: current_event_seq,
            ns_tgid,
            ns_tid,
            uid_gid,
            euid_egid,
            suid_sgid,
            ns_ppid_pgid,
            blocked,
            altstack_sp,
            altstack_size,
            meta_flags,
            cgroup_id,
            rlim_nofile_packed,
        })
    }
    #[cfg(not(target_os = "none"))]
    {
        let _ = (pid, need_line1);
        None
    }
}

/// Try the lock-free per-CPU syscall entry cache before taking any per-CPU
/// frame-binding callbacks or `PROCESS_TABLE` / `PCB` locks.
#[inline]
pub fn try_syscall_entry_fast_cache(
    pid: ProcessId,
    syscall_num: u64,
    args: &[u64; 6],
) -> Option<SyscallEntryState> {
    #[cfg(target_os = "none")]
    {
        if !matches!(syscall_num, 15 | 59 | 322 | 517) {
            return try_read_syscall_entry_cache(pid, syscall_num, args);
        }
    }
    #[cfg(not(target_os = "none"))]
    {
        let _ = (pid, syscall_num, args);
    }
    None
}

/// Consolidated syscall-entry path: consumes any posted fatal exit, snapshots
/// the syscall-frame binding when needed, runs the atomic-gated seccomp/pledge
/// evaluation, snapshots `(tgid, credentials)` for LSM, and resolves read-only
/// `getpid`/`gettid` namespace IDs — using the lock-free per-CPU seqlock cache
/// for clean single-threaded tasks and borrowing under one `PROCESS_TABLE` +
/// `PCB` lock on cache miss.
pub fn syscall_entry_prepare(
    pid: ProcessId,
    syscall_num: u64,
    args: &[u64; 6],
    binding: Option<(u64, u64)>,
    want_snapshot: bool,
) -> SyscallEntryState {
    #[cfg(target_os = "none")]
    if !want_snapshot && !matches!(syscall_num, 15 | 59 | 322 | 517) {
        if let Some(hit) = try_read_syscall_entry_cache(pid, syscall_num, args) {
            return hit;
        }
    }

    // Borrow `&ProcessArc` directly under `PROCESS_TABLE.read()` without atomic
    // `Arc::clone` / `Arc::drop` when the entry/exit clean fast path applies.
    // Lock order: `PROCESS_TABLE` -> `Process`.
    let table = PROCESS_TABLE.read();
    let Some(Some(proc_ref)) = table.get(pid) else {
        return SyscallEntryState::MissingProcess;
    };
    let mut proc = proc_ref.lock();
    // Snapshot `SYSCALL_SLOW_EVENT_SEQ` under `proc.lock()` BEFORE inspecting
    // any task state so any concurrent writer (signal, kill, exec_handoff,
    // credentials, seccomp) that races after we release `proc.lock()` is
    // guaranteed to advance `SYSCALL_SLOW_EVENT_SEQ` strictly after `entry_seq`.
    let entry_event_seq = syscall_slow_event_seq();
    let decision = syscall_safe_point_locked(&mut proc, binding.is_some());
    if let SyscallSafePoint::Exit(exit_code) = decision {
        return SyscallEntryState::Exit(exit_code);
    }
    let multi_member = proc.thread_group.members() > 1;
    let has_custom_handler = proc.sigactions.has_custom_handler();
    if let Some((frame_ptr, owner)) = binding {
        proc.saved_frame_ptr = frame_ptr;
        proc.saved_frame_owner = owner;
        proc.ptrace_orig_rax = syscall_num;
        proc.ptrace_syscall_orig_valid = true;
    } else if want_snapshot
        || matches!(syscall_num, 15 | 59 | 322 | 517)
        || proc.in_signal_handler
        || proc.exec_handoff.is_some()
        || proc.tracer_pid.is_some()
        || multi_member
        || has_custom_handler
    {
        proc.saved_frame_ptr = 0;
        proc.saved_frame_owner = 0;
    }
    let exec_handoff = matches!(decision, SyscallSafePoint::ExecHandoff);
    let verdict = if exec_handoff {
        SeccompVerdict::allow()
    } else {
        evaluate_seccomp_locked(&proc, syscall_num, args)
    };
    let tgid = proc.tgid;
    let (creds, suid_sgid) = match proc.credentials.try_read() {
        Some(c) => (
            Some(CredentialIds {
                uid: c.uid,
                gid: c.gid,
                euid: c.euid,
                egid: c.egid,
            }),
            Some((c.suid, c.sgid)),
        ),
        None => (None, None),
    };
    let ns_tid_opt = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain);
    let ns_tgid_opt = if proc.tgid != proc.pid {
        (proc.ns_tgid != 0).then_some(proc.ns_tgid)
    } else {
        ns_tid_opt
    };
    let fast_ns_id = if syscall_num == 39 {
        Some(ns_tgid_opt.ok_or(()))
    } else if syscall_num == 186 {
        Some(ns_tid_opt.ok_or(()))
    } else {
        None
    };

    let is_traced = proc.tracer_pid.is_some();
    let no_pending_signals = proc.pending_signals.bits() == 0
        && proc.thread_group.shared_pending() == 0
        && proc.ptrace_injected_sig.is_none()
        && proc.ptrace_deferred_sig.is_none();
    let entry_clean = !multi_member
        && !exec_handoff
        && !proc.exec_in_progress
        && !is_traced
        && proc.ptrace_restart_deadline.is_none()
        && !matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
        && proc.rseq_addr == 0
        && proc.poll_restore_blocked.is_none()
        && !proc.pending_kill.load(Ordering::SeqCst)
        && (no_pending_signals || !crate::signal::has_deliverable_signal_locked(&proc));

    let can_cache = entry_clean
        && no_pending_signals
        && !proc.has_seccomp_or_pledge.load(Ordering::Acquire)
        && !has_custom_handler
        && !proc.in_signal_handler;

    let cache_base = if can_cache {
        match (creds, suid_sgid, ns_tgid_opt, ns_tid_opt) {
            (Some(c), Some((suid, sgid)), Some(ntgid), Some(ntid)) if ntgid != 0 && ntid != 0 => {
                let own_ppid = proc.ppid;
                let global_pgid = proc.thread_group.pgid();
                let global_sid = proc.thread_group.sid();
                let owning_ns = crate::pid_namespace::owning_namespace(&proc.pid_ns_chain);
                let rl_nofile = proc.rlimits[RLIMIT_NOFILE];
                let (rlim_nofile_cur, rlim_nofile_max) = if rl_nofile.rlim_cur < u32::MAX as u64
                    && rl_nofile.rlim_max < u32::MAX as u64
                {
                    (rl_nofile.rlim_cur as u32, rl_nofile.rlim_max as u32)
                } else {
                    (u32::MAX, u32::MAX)
                };
                let ns_pgid = match &owning_ns {
                    None if global_pgid < u32::MAX as usize => global_pgid as u32,
                    Some(ns) if ns.is_root() && global_pgid < u32::MAX as usize => {
                        global_pgid as u32
                    }
                    Some(_) if global_pgid == tgid && ntgid < u32::MAX as usize => ntgid as u32,
                    _ => u32::MAX,
                };
                let ns_sid = match &owning_ns {
                    None if (global_sid as u64) < NS_SID_PACKED_SENTINEL => global_sid as u32,
                    Some(ns) if ns.is_root() && (global_sid as u64) < NS_SID_PACKED_SENTINEL => {
                        global_sid as u32
                    }
                    Some(_) if global_sid == tgid && (ntgid as u64) < NS_SID_PACKED_SENTINEL => {
                        ntgid as u32
                    }
                    _ => u32::MAX,
                };
                let ext = SyscallEntryFastCache {
                    suid,
                    sgid,
                    ns_ppid: if own_ppid == 0 { 0 } else { u32::MAX },
                    ns_pgid,
                    ns_sid,
                    blocked: proc.blocked,
                    altstack_sp: proc.sigaltstack.sp,
                    altstack_size: proc.sigaltstack.size,
                    altstack_flags: proc.sigaltstack.flags,
                    nice: proc.nice.clamp(-20, 19) as i8,
                    all_sigactions_dfl: !proc.sigactions.was_mutated(),
                    is_root_user_ns: proc.user_ns.is_root(),
                    cgroup_id: proc.cgroup_id,
                    rlim_nofile_cur,
                    rlim_nofile_max,
                };
                Some((c, ntgid, ntid, own_ppid, owning_ns, ext))
            }
            _ => None,
        }
    } else {
        None
    };

    let fast_clean_tail = entry_clean && syscall_clean_tail_eligible_with_args(syscall_num, args);
    if fast_clean_tail {
        drop(proc);
        // Resolve `ns_ppid` while `PROCESS_TABLE.read()` is still held (after dropping
        // `proc`, so lock order remains strictly `PROCESS_TABLE -> single PCB`).
        let cache_payload = cache_base.map(|(c, ntgid, ntid, own_ppid, owning_ns, mut ext)| {
            if own_ppid != 0 {
                let parent_global = match table.get(own_ppid).and_then(|s| s.as_ref()) {
                    Some(parent_arc) => parent_arc.lock().tgid,
                    None => own_ppid,
                };
                ext.ns_ppid = match &owning_ns {
                    None if parent_global < u32::MAX as usize => parent_global as u32,
                    Some(ns) if ns.is_root() && parent_global < u32::MAX as usize => {
                        parent_global as u32
                    }
                    Some(ns) => ns
                        .lookup_ns_pid(parent_global)
                        .and_then(|id| (id < u32::MAX as usize).then_some(id as u32))
                        .unwrap_or(u32::MAX),
                    _ => u32::MAX,
                };
            }
            (c, ntgid, ntid, ext)
        });
        drop(table);
        let fast_cache = if syscall_needs_extended_entry_cache(syscall_num) {
            cache_payload.as_ref().map(|(_, _, _, ext)| *ext)
        } else {
            None
        };
        #[cfg(target_os = "none")]
        if let Some((c, ntgid, ntid, ext)) = cache_payload {
            populate_syscall_entry_cache(entry_event_seq, pid, tgid, ntgid, ntid, c, ext);
        }
        return SyscallEntryState::Ready {
            proc_arc: None,
            exec_handoff: false,
            verdict,
            tgid,
            creds,
            fast_ns_id,
            fast_cache,
            fast_clean_tail: true,
            entry_event_seq,
            is_traced: false,
        };
    }

    // GAP-5 G7 (review D3): a handler entered from an interrupt raised the
    // mask without a recalculation (that path cannot take PROCESS_TABLE). Hand
    // group signals it can no longer take to another member before this call
    // can block.
    let retarget =
        (multi_member && proc.recalc_shared_signals(false)).then(|| Arc::clone(&proc.thread_group));
    let proc_arc = Arc::clone(proc_ref);
    drop(proc);
    let cache_payload = cache_base.map(|(c, ntgid, ntid, own_ppid, owning_ns, mut ext)| {
        if own_ppid != 0 {
            let parent_global = match table.get(own_ppid).and_then(|s| s.as_ref()) {
                Some(parent_arc) => parent_arc.lock().tgid,
                None => own_ppid,
            };
            ext.ns_ppid = match &owning_ns {
                None if parent_global < u32::MAX as usize => parent_global as u32,
                Some(ns) if ns.is_root() && parent_global < u32::MAX as usize => {
                    parent_global as u32
                }
                Some(ns) => ns
                    .lookup_ns_pid(parent_global)
                    .and_then(|id| (id < u32::MAX as usize).then_some(id as u32))
                    .unwrap_or(u32::MAX),
                _ => u32::MAX,
            };
        }
        (c, ntgid, ntid, ext)
    });
    drop(table);
    if let Some(group) = retarget {
        retarget_shared_signals(pid, &group);
    }
    let fast_cache = if syscall_needs_extended_entry_cache(syscall_num) {
        cache_payload.as_ref().map(|(_, _, _, ext)| *ext)
    } else {
        None
    };
    #[cfg(target_os = "none")]
    if let Some((c, ntgid, ntid, ext)) = cache_payload {
        populate_syscall_entry_cache(entry_event_seq, pid, tgid, ntgid, ntid, c, ext);
    }
    SyscallEntryState::Ready {
        proc_arc: Some(proc_arc),
        exec_handoff,
        verdict,
        tgid,
        creds,
        fast_ns_id,
        fast_cache,
        fast_clean_tail: false,
        entry_event_seq,
        is_traced,
    }
}

/// Syscall-entry safe point: consume a posted fatal exit, snapshot the live
/// frame binding (`binding`, `None` when invalid) when the caller asks for it
/// or the task is in a group with more than one member (a non-leader's exec
/// may need this frame), and report a pending handoff. One PCB lock.
pub fn syscall_entry_safe_point(
    pid: ProcessId,
    binding: Option<(u64, u64)>,
    want_snapshot: bool,
) -> SyscallSafePoint {
    let Some(proc_arc) = get_process(pid) else {
        return SyscallSafePoint::Continue;
    };
    let mut proc = proc_arc.lock();
    let decision = syscall_safe_point_locked(&mut proc, binding.is_some());
    if let SyscallSafePoint::Exit(_) = decision {
        return decision;
    }
    let multi_member = proc.thread_group.members() > 1;
    if want_snapshot || proc.exec_handoff.is_some() || proc.tracer_pid.is_some() || multi_member {
        let (frame_ptr, owner) = binding.unwrap_or((0, 0));
        proc.saved_frame_ptr = frame_ptr;
        proc.saved_frame_owner = owner;
    }
    // GAP-5 G7 (review D3): a handler entered from an interrupt raised the
    // mask without a recalculation (that path cannot take PROCESS_TABLE). Hand
    // group signals it can no longer take to another member before this call
    // can block.
    let retarget =
        (multi_member && proc.recalc_shared_signals(false)).then(|| Arc::clone(&proc.thread_group));
    drop(proc);
    if let Some(group) = retarget {
        retarget_shared_signals(pid, &group);
    }
    decision
}

/// Syscall-return safe point: like `take_pending_process_exit`, and reports a
/// pending handoff when the frame binding saved at entry belongs to `pid`.
pub fn syscall_return_safe_point(pid: ProcessId) -> SyscallSafePoint {
    let Some(proc_arc) = get_process(pid) else {
        return SyscallSafePoint::Continue;
    };
    let mut proc = proc_arc.lock();
    let frame_bound = proc.saved_frame_ptr != 0 && proc.saved_frame_owner == pid as u64;
    syscall_safe_point_locked(&mut proc, frame_bound)
}

/// Timer-interrupt return to ring 3 (try-lock only): the trampoline address
/// when this task has a ready handoff and no posted fatal exit.
pub fn try_exec_handoff_stub(pid: ProcessId) -> Option<u64> {
    if EXEC_HANDOFFS_PENDING.load(Ordering::Acquire) == 0 {
        return None;
    }
    let Some(Some(proc_arc)) = try_get_process(pid) else {
        return None;
    };
    let proc = proc_arc.try_lock()?;
    if proc.pending_kill.load(Ordering::Acquire) {
        return None;
    }
    proc.exec_handoff
        .as_ref()
        .map(|handoff| handoff.stub_va)
        .filter(|&stub_va| stub_va != 0)
}

/// R115-1 FIX: Request that a remote process terminates itself at a safe point.
///
/// Used by `exit_group()` to avoid cross-CPU UAF: sibling threads may be running
/// on other CPUs, so we cannot directly call `terminate_process()`. Instead, we
/// set a pending-kill flag that the target consumes on its next syscall return.
///
/// Returns `true` if the request was posted, `false` if the process does not
/// exist or is already zombie/terminated.
pub fn request_process_exit(pid: ProcessId, exit_code: i32) -> bool {
    let proc_arc = match get_process(pid) {
        Some(p) => p,
        None => return false,
    };

    request_process_exit_arc(&proc_arc, exit_code)
}

/// GAP-5 exec step 2: post an exit to `proc_arc` unless one is already
/// pending, so a concurrent fatal post keeps its own exit code.
pub fn request_process_exit_if_unposted(proc_arc: &ProcessArc, exit_code: i32) -> bool {
    let post = {
        let mut proc = proc_arc.lock();
        if proc.pending_kill.load(Ordering::Acquire) {
            return true;
        }
        request_process_exit_locked(&mut proc, exit_code, crate::get_ticks())
    };
    finish_process_exit_request(post)
}

/// RF178-14 FIX: Post a fatal-exit request against an already-authorized
/// process identity. Holding the Arc binds the request to that generation and
/// prevents a PID-reuse relookup from killing an unrelated process.
pub fn request_process_exit_arc(proc_arc: &ProcessArc, exit_code: i32) -> bool {
    let post = {
        let mut proc = proc_arc.lock();
        request_process_exit_locked(&mut proc, exit_code, crate::get_ticks())
    };
    finish_process_exit_request(post)
}

/// RF178-35 post-lock action token. First publication or runnable-state repair
/// requests one broadcast; an already-runnable repost is recorded without IPI
/// amplification. Callers finish the token only after dropping all guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub(crate) enum FatalExitPost {
    None,
    Posted,
    Kick,
    Broadcast,
}

impl FatalExitPost {
    #[inline]
    pub(crate) fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Broadcast, _) | (_, Self::Broadcast) => Self::Broadcast,
            (Self::Kick, _) | (_, Self::Kick) => Self::Kick,
            (Self::Posted, _) | (_, Self::Posted) => Self::Posted,
            (Self::None, Self::None) => Self::None,
        }
    }

    #[inline]
    pub(crate) fn kicks(self) -> bool {
        matches!(self, Self::Kick | Self::Broadcast)
    }
}

/// Atomically publish a fatal exit and make every non-running live task
/// selectable. The caller must hold this exact PCB's guard.
pub(crate) fn request_process_exit_locked(
    proc: &mut Process,
    exit_code: i32,
    now_tick: u64,
) -> FatalExitPost {
    if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
        return FatalExitPost::None;
    }

    let was_pending = proc.pending_kill.load(Ordering::Acquire);
    let was_stopped = proc.stopped || proc.ptrace_stopped;

    // Running and the Ready+on_cpu switch transient already own a CPU. Every
    // other *published* live state must become Ready in place; scheduler queues
    // retain blocked/sleeping/stopped PCBs, so no queue move is required.
    //
    // R180-19 review-fix: Provisioning is the scheduler-admission transaction's
    // unpublished state. A remote SIGKILL/OOM/namespace-cascade request may post
    // `pending_kill`, but it must not turn that reserved child Ready before fork
    // or clone commits the rest of its PCB/MM state. The eventual admission
    // commit publishes Ready and the already-posted fatal request is then
    // consumed at the ordinary safe point.
    let actively_running = proc.on_cpu.load(Ordering::Acquire)
        && matches!(proc.state, ProcessState::Running | ProcessState::Ready);
    let needs_ready = proc.state != ProcessState::Provisioning
        && !actively_running
        && proc.state != ProcessState::Ready;

    // RF178-35 FIX: publish the fatal request before making a parked task
    // selectable. Every consumer that can act on the request takes this PCB
    // guard, so it cannot observe the post-publication normalization half-done.
    proc.pending_exit_code.store(exit_code, Ordering::Relaxed);
    proc.pending_kill.store(true, Ordering::Release);
    bump_syscall_slow_event_seq();

    let transitioned = needs_ready || (proc.state == ProcessState::Ready && was_stopped);
    if transitioned {
        // Keep `stopped` set through this call so a newly runnable residence
        // begins a fresh starvation-aging epoch.
        proc.enter_ready_at(now_tick);
    }
    clear_stopped_locked(proc);
    proc.ptrace_stopped = false;
    proc.ptrace_stop_pending = false;

    if !was_pending || needs_ready || was_stopped {
        if let Some(queue) = crate::steal_hint::hint().queue_cpu(proc.pid) {
            if !transitioned {
                // C3 repair 3 audit fix (F1): Running / already-Ready targets
                // skipped `enter_ready_at`; record their queue CPU so
                // `kick_published` targets them even when another CPU is
                // already in `published[this]`.
                crate::wait_kick::note_ready_on(queue);
            }
            FatalExitPost::Kick
        } else {
            // Queue CPU unknown (Provisioning or transiently migrating): force
            // a broadcast so unrelated bits in `published[this]` cannot
            // suppress the kick.
            FatalExitPost::Broadcast
        }
    } else {
        FatalExitPost::Posted
    }
}

/// Apply a job-control stop while preserving fatal-exit precedence.
/// The caller must hold this exact PCB's guard.
///
/// GAP-5 exec (review F2): while the group drains for an exec, or this leader
/// holds a handed-over exec, a stop is dropped (Linux ignores group stops while
/// `group_exec_task` is set); a stopped leader would hold up the exec and the
/// exec'ing thread's staging admission indefinitely.
pub(crate) fn try_mark_job_control_stopped_locked(proc: &mut Process) -> bool {
    if proc.pending_kill.load(Ordering::Acquire)
        || proc.exec_handoff.is_some()
        || proc.thread_group.exec_draining()
    {
        return false;
    }
    proc.stopped = true;
    true
}

/// Mark a tracee as parked in an acknowledged ptrace stop (distinct from
/// ordinary job-control `stopped` so `SIGCONT` cannot release the tracee).
pub(crate) fn try_mark_ptrace_stopped_locked(proc: &mut Process) -> bool {
    if proc.pending_kill.load(Ordering::Acquire)
        || proc.exec_handoff.is_some()
        || proc.thread_group.exec_draining()
    {
        return false;
    }
    proc.ptrace_stopped = true;
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopBarrierState {
    Wait,
    Resumed,
    Fatal(i32),
}

fn stop_barrier_state(proc: &Process, pid: ProcessId, generation: u64) -> StopBarrierState {
    // The executing stack pins this live identity through on_cpu / pending-prev.
    // Losing it cannot be recovered by returning to its old user frame.
    assert_eq!((proc.pid, proc.generation), (pid, generation));
    assert!(!matches!(
        proc.state,
        ProcessState::Zombie | ProcessState::Terminated
    ));
    if proc.pending_kill.load(Ordering::Acquire) {
        StopBarrierState::Fatal(proc.pending_exit_code.load(Ordering::Acquire))
    } else if proc.stopped || proc.ptrace_stopped || proc.state == ProcessState::Stopped {
        StopBarrierState::Wait
    } else {
        StopBarrierState::Resumed
    }
}

fn ptrace_barrier_state(proc: &Process, pid: ProcessId, generation: u64) -> StopBarrierState {
    assert_eq!((proc.pid, proc.generation), (pid, generation));
    assert!(!matches!(
        proc.state,
        ProcessState::Zombie | ProcessState::Terminated
    ));
    if proc.pending_kill.load(Ordering::Acquire) {
        StopBarrierState::Fatal(proc.pending_exit_code.load(Ordering::Acquire))
    } else if proc.ptrace_stopped || proc.ptrace_listening {
        StopBarrierState::Wait
    } else {
        StopBarrierState::Resumed
    }
}

/// Keep a ptrace-stopped task parked until the tracer explicitly resumes or
/// detaches it, or a fatal signal (`SIGKILL`) arrives.
///
/// Also handles `PTRACE_LISTEN` after non-group-stop `PTRACE_EVENT_STOP` and
/// any follow-up `ptrace_request_stop_sig` (such as a `PTRACE_INTERRUPT` queued
/// while stopped or arriving during `PTRACE_LISTEN`, or `SIGCONT` waking
/// `PTRACE_LISTEN`) before returning to execution.
///
/// Unlike `wait_for_job_control_resume`, returns `Some(exit_code)` on fatal
/// termination instead of halting directly so callers can unwind and release
/// any transient `Arc<Process>` references before calling `terminate_self_and_halt`.
pub(crate) fn wait_for_ptrace_resume(pid: ProcessId, generation: u64) -> Option<i32> {
    use x86_64::instructions::interrupts;

    let entered_with_interrupts = interrupts::are_enabled();
    let mut attempted_schedule = false;
    loop {
        interrupts::disable();
        assert_eq!(current_pid(), Some(pid));
        let mut notify_tracer: Option<(ProcessId, u8, u8)> = None;
        let mut refresh_uid_creds: Option<Arc<SharedCredentials>> = None;
        let state = match try_get_process(pid) {
            None => StopBarrierState::Wait,
            Some(None) => panic!("executing ptrace-stopped task disappeared"),
            Some(Some(arc)) => {
                let observed = match arc.try_lock() {
                    Some(mut proc) => {
                        if let Some(tpid) = proc.tracer_pid {
                            if !proc.pending_kill.load(Ordering::Acquire)
                                && !proc.ptrace_stopped
                                && proc.ptrace_request_stop_sig != 0
                            {
                                if proc.ptrace_siginfo_uid_pending {
                                    if let Some(creds) = proc.shared_credentials().try_read() {
                                        proc.ptrace_siginfo[20..24]
                                            .copy_from_slice(&creds.uid.to_le_bytes());
                                        proc.ptrace_siginfo_uid_pending = false;
                                    } else {
                                        refresh_uid_creds = Some(proc.shared_credentials());
                                    }
                                }
                                if refresh_uid_creds.is_none() {
                                    let req_sig =
                                        core::mem::take(&mut proc.ptrace_request_stop_sig);
                                    let req_ev = core::mem::take(&mut proc.ptrace_stop_event_code);
                                    proc.ptrace_stopped = true;
                                    proc.ptrace_in_signal_stop = false;
                                    proc.ptrace_stop_sig = req_sig;
                                    proc.ptrace_stop_event_code = req_ev;
                                    proc.ptrace_stop_pending = true;
                                    proc.ptrace_stop_seq = proc.ptrace_stop_seq.wrapping_add(1);
                                    proc.state = ProcessState::Stopped;
                                    notify_tracer = Some((tpid, req_sig, req_ev));
                                }
                            }
                        }
                        if (proc.ptrace_stopped || proc.ptrace_listening)
                            && !proc.pending_kill.load(Ordering::Acquire)
                            && proc.state != ProcessState::Stopped
                        {
                            proc.state = ProcessState::Stopped;
                        }
                        if refresh_uid_creds.is_some() {
                            StopBarrierState::Wait
                        } else {
                            ptrace_barrier_state(&proc, pid, generation)
                        }
                    }
                    None => StopBarrierState::Wait,
                };
                observed
            }
        };
        if let Some(creds_arc) = refresh_uid_creds {
            interrupts::enable();
            let ruid = creds_arc.begin_authorization().read().uid;
            if let Some(arc) = get_process(pid) {
                let mut proc = arc.lock();
                if proc.ptrace_siginfo_uid_pending {
                    proc.ptrace_siginfo[20..24].copy_from_slice(&ruid.to_le_bytes());
                    proc.ptrace_siginfo_uid_pending = false;
                }
            }
            continue;
        }
        if let Some((tpid, stop_sig, stop_ev)) = notify_tracer {
            interrupts::enable();
            notify_tracer_of_ptrace_event(tpid, pid, stop_sig, stop_ev);
            interrupts::disable();
        }
        match state {
            StopBarrierState::Resumed => {
                if entered_with_interrupts {
                    interrupts::enable();
                }
                return None;
            }
            StopBarrierState::Fatal(code) => {
                if entered_with_interrupts {
                    interrupts::enable();
                }
                return Some(code);
            }
            StopBarrierState::Wait => {}
        }
        if attempted_schedule {
            interrupts::enable_and_hlt();
            attempted_schedule = false;
        } else {
            interrupts::enable();
            if crate::scheduler_hook::process_deferred_work_ready()
                && !cpu_local::current_cpu().in_irq()
            {
                crate::scheduler_hook::drain_and_force_reschedule();
            } else {
                crate::scheduler_hook::force_reschedule();
            }
            attempted_schedule = true;
        }
    }
}

/// Keep a self-stopped task in process context until CONT or a fatal request.
/// Call only without locks or transient owners that a no-return exit would leak.
/// Interrupts may be enabled while waiting; the entry IF state is restored on
/// return. No scheduler-state rewrite may discard an unrelated I/O wait here.
pub(crate) fn wait_for_job_control_resume(pid: ProcessId, generation: u64) {
    use x86_64::instructions::interrupts;

    let entered_with_interrupts = interrupts::are_enabled();
    let mut attempted_schedule = false;
    loop {
        interrupts::disable();
        assert_eq!(current_pid(), Some(pid));
        // IF-off lookup and observation are try-only. All Arc/guard temporaries
        // are gone before either scheduling, HLT, or local fatal termination.
        let mut notify_tracer: Option<(ProcessId, u8, u8)> = None;
        let mut refresh_uid_creds: Option<Arc<SharedCredentials>> = None;
        let state = match try_get_process(pid) {
            None => StopBarrierState::Wait,
            Some(None) => panic!("executing stopped task disappeared"),
            Some(Some(arc)) => {
                let observed = match arc.try_lock() {
                    Some(mut proc) => {
                        // Wave 4: Rendezvous with pending PTRACE_ATTACH or
                        // PTRACE_INTERRUPT while parked in a job-control stop:
                        // bind our live user frame, publish the ptrace stop,
                        // preserve `proc.stopped`, and notify the tracer.
                        if let Some(tpid) = proc.tracer_pid {
                            if !proc.ptrace_stopped && proc.ptrace_request_stop_sig != 0 {
                                if proc.ptrace_siginfo_uid_pending {
                                    if let Some(creds) = proc.shared_credentials().try_read() {
                                        proc.ptrace_siginfo[20..24]
                                            .copy_from_slice(&creds.uid.to_le_bytes());
                                        proc.ptrace_siginfo_uid_pending = false;
                                    } else {
                                        refresh_uid_creds = Some(proc.shared_credentials());
                                    }
                                }
                                if refresh_uid_creds.is_none() {
                                    let (fp, owner) =
                                        crate::syscall::current_syscall_frame_binding();
                                    if crate::syscall::is_valid_frame_binding(fp, owner, pid) {
                                        proc.saved_frame_ptr = fp;
                                        proc.saved_frame_owner = owner;
                                    }
                                    if !proc.ptrace_syscall_orig_valid
                                        && !proc.ptrace_irq_rip_rflags.is_irq()
                                        && proc.saved_frame_ptr != 0
                                        && proc.saved_frame_owner == pid as u64
                                    {
                                        // SAFETY: tracee's own live syscall frame under PCB lock.
                                        let nr = unsafe {
                                            (*(proc.saved_frame_ptr
                                                as *const crate::syscall::SyscallFrame))
                                                .rax
                                        };
                                        proc.ptrace_orig_rax = nr;
                                        proc.ptrace_syscall_orig_valid = true;
                                    }
                                    let req_sig =
                                        core::mem::take(&mut proc.ptrace_request_stop_sig);
                                    let req_ev = core::mem::take(&mut proc.ptrace_stop_event_code);
                                    proc.ptrace_stopped = true;
                                    proc.ptrace_in_signal_stop = false;
                                    proc.ptrace_stop_sig = req_sig;
                                    proc.ptrace_stop_event_code = req_ev;
                                    proc.ptrace_stop_pending = true;
                                    proc.ptrace_stop_seq = proc.ptrace_stop_seq.wrapping_add(1);
                                    proc.state = ProcessState::Stopped;
                                    notify_tracer = Some((tpid, req_sig, req_ev));
                                }
                            }
                        }
                        if (proc.stopped || proc.ptrace_stopped)
                            && !proc.pending_kill.load(Ordering::Acquire)
                            && proc.state != ProcessState::Stopped
                        {
                            proc.state = ProcessState::Stopped;
                        }
                        stop_barrier_state(&proc, pid, generation)
                    }
                    None => StopBarrierState::Wait,
                };
                observed
            }
        };
        if let Some(creds_arc) = refresh_uid_creds {
            interrupts::enable();
            let ruid = creds_arc.begin_authorization().read().uid;
            if let Some(arc) = get_process(pid) {
                let mut proc = arc.lock();
                if proc.ptrace_siginfo_uid_pending {
                    proc.ptrace_siginfo[20..24].copy_from_slice(&ruid.to_le_bytes());
                    proc.ptrace_siginfo_uid_pending = false;
                }
            }
            continue;
        }
        if let Some((tpid, stop_sig, stop_ev)) = notify_tracer {
            interrupts::enable();
            notify_tracer_of_ptrace_event(tpid, pid, stop_sig, stop_ev);
            interrupts::disable();
        }
        match state {
            StopBarrierState::Resumed => {
                if entered_with_interrupts {
                    interrupts::enable();
                }
                return;
            }
            StopBarrierState::Fatal(code) => terminate_self_and_halt(pid, code),
            StopBarrierState::Wait => {}
        }
        if attempted_schedule {
            // A scheduler attempt may have returned on contention or no runnable
            // candidate. The atomic STI/HLT pair admits pending timer/IPI work;
            // every wake repeats the identity/fatal/stop observation.
            interrupts::enable_and_hlt();
            attempted_schedule = false;
        } else {
            interrupts::enable();
            if crate::scheduler_hook::process_deferred_work_ready()
                && !cpu_local::current_cpu().in_irq()
            {
                crate::scheduler_hook::drain_and_force_reschedule();
            } else {
                crate::scheduler_hook::force_reschedule();
            }
            attempted_schedule = true;
        }
    }
}

/// Resume an exact resident PCB while its caller holds the state lock. This is
/// shared with the scheduler so SIGCONT generation and resume cannot reorder
/// around a concurrently generated stop. Only the subsequent kick is deferred.
pub fn resume_job_control_locked(
    proc: &mut Process,
    expected_pid: ProcessId,
    expected_generation: u64,
) -> bool {
    if proc.pid != expected_pid
        || proc.generation != expected_generation
        || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
    {
        return false;
    }
    // Ordinary SIGCONT cannot release a debugger-owned ptrace stop; it only
    // clears any overlaid job-control `stopped` latch.
    if proc.ptrace_stopped {
        proc.stopped = false;
        proc.ptrace_group_stop_sig = 0;
        return false;
    }
    if !proc.stopped && proc.state != ProcessState::Stopped {
        return false;
    }
    proc.ptrace_group_stop_sig = 0;
    // Wave 4 (`PTRACE_LISTEN`): when `SIGCONT` wakes a seized tracee parked in
    // a group-stop listening state, queue a follow-up `PTRACE_EVENT_STOP` trap
    // so `wait_for_job_control_resume` notifies the tracer on resume.
    if core::mem::take(&mut proc.ptrace_listening)
        && proc.tracer_pid.is_some()
        && proc.ptrace_seized
        && proc.ptrace_request_stop_sig == 0
    {
        let trap = crate::signal::Signal::SIGTRAP.as_u8();
        let ev: u8 = 128; // PTRACE_EVENT_STOP
        let self_ns_pid =
            crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain).unwrap_or(proc.pid);
        let (ruid, uid_pending) = match proc.shared_credentials().try_read() {
            Some(c) => (c.uid, false),
            None => (65534, true),
        };
        proc.ptrace_siginfo = crate::syscall::make_ptrace_siginfo_with_code(
            trap,
            ((ev as i32) << 8) | (trap as i32),
            self_ns_pid,
            ruid,
        );
        proc.ptrace_siginfo_valid = true;
        proc.ptrace_siginfo_uid_pending = uid_pending;
        proc.ptrace_request_stop_sig = trap;
        proc.ptrace_stop_event_code = ev;
    }
    let make_ready = matches!(proc.state, ProcessState::Ready | ProcessState::Stopped)
        || (proc.state == ProcessState::Blocked && crate::signal::should_abort_pending_block(proc));
    if make_ready {
        proc.enter_ready_at(crate::get_ticks());
    }
    clear_stopped_locked(proc);
    make_ready
}

/// Explicitly release a debugger-owned ptrace stop (`PTRACE_CONT`,
/// `PTRACE_SYSCALL`, `PTRACE_SINGLESTEP`, `PTRACE_DETACH`, or tracer exit).
///
/// Preserves any independent job-control `proc.stopped` state so detaching a
/// seized task stopped by ordinary `SIGSTOP` does not spuriously resume it.
pub(crate) fn resume_ptrace_stop_locked(
    proc: &mut Process,
    expected_pid: ProcessId,
    expected_generation: u64,
) -> bool {
    if proc.pid != expected_pid
        || proc.generation != expected_generation
        || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated)
    {
        return false;
    }
    if !proc.ptrace_stopped {
        return false;
    }
    proc.ptrace_stopped = false;
    // If an independent job-control stop is also active, keep the task stopped
    // until a matching `SIGCONT` clears `proc.stopped`.
    if proc.stopped {
        return false;
    }
    let make_ready = matches!(proc.state, ProcessState::Ready | ProcessState::Stopped)
        || (proc.state == ProcessState::Blocked && crate::signal::should_abort_pending_block(proc));
    if make_ready {
        proc.enter_ready_at(crate::get_ticks());
    }
    clear_stopped_locked(proc);
    make_ready
}

/// Complete a fatal request after all locks have been released.
pub(crate) fn finish_process_exit_request(post: FatalExitPost) -> bool {
    match post {
        FatalExitPost::None => false,
        FatalExitPost::Posted => true,
        FatalExitPost::Kick => {
            let _ = crate::signal::kernel_kick_published();
            true
        }
        FatalExitPost::Broadcast => {
            let _ = crate::wait_kick::kick_broadcast();
            true
        }
    }
}

/// RF178-35 executable state-matrix probe for fatal publication.
pub fn run_fatal_exit_publication_self_test() {
    let mut proc = Process::new(0x178_3501, 1, String::from("rf178-35-fatal"), 120);
    let group_token = Arc::clone(&proc.thread_group);
    let unrelated_group_token = Arc::new(ThreadGroup::new());
    assert!(Arc::ptr_eq(&proc.thread_group, &group_token));
    assert!(!Arc::ptr_eq(&proc.thread_group, &unrelated_group_token,));
    let live_states = [
        (ProcessState::Provisioning, false),
        (ProcessState::Provisioning, true),
        (ProcessState::Ready, false),
        (ProcessState::Ready, true),
        (ProcessState::Running, false),
        (ProcessState::Running, true),
        (ProcessState::Blocked, false),
        (ProcessState::Blocked, true),
        (ProcessState::Sleeping, false),
        (ProcessState::Sleeping, true),
        (ProcessState::Stopped, false),
        (ProcessState::Stopped, true),
    ];

    let mut case = 0usize;
    for (state, on_cpu) in live_states.iter().copied() {
        for stopped in [false, true] {
            proc.state = state;
            proc.stopped = stopped;
            proc.on_cpu.store(on_cpu, Ordering::Release);
            proc.pending_kill.store(false, Ordering::Release);
            proc.socket_timeout_marker.store(0x3501, Ordering::Release);
            proc.wq_timeout_marker.store(0x3503, Ordering::Release);
            let code = 0x3500 + case as i32;
            assert!(request_process_exit_locked(&mut proc, code, case as u64).kicks());
            let actively_running =
                on_cpu && matches!(state, ProcessState::Running | ProcessState::Ready);
            let expected = if state == ProcessState::Provisioning {
                ProcessState::Provisioning
            } else if !actively_running && state != ProcessState::Ready
                || (state == ProcessState::Ready && stopped)
            {
                ProcessState::Ready
            } else {
                state
            };
            assert_eq!(proc.state, expected);
            assert!(!proc.stopped);
            assert_eq!(proc.on_cpu.load(Ordering::Acquire), on_cpu);
            assert_eq!(proc.socket_timeout_marker.load(Ordering::Acquire), 0x3501);
            assert_eq!(proc.wq_timeout_marker.load(Ordering::Acquire), 0x3503);
            assert!(proc.pending_kill.load(Ordering::Acquire));
            assert_eq!(proc.pending_exit_code.load(Ordering::Acquire), code);
            case += 1;
        }
    }

    // A first publication kicks; a redundant, already-runnable repost only
    // updates the code and cannot amplify cross-CPU IPIs.
    proc.state = ProcessState::Ready;
    proc.stopped = false;
    proc.on_cpu.store(false, Ordering::Release);
    proc.pending_kill.store(false, Ordering::Release);
    assert!(request_process_exit_locked(&mut proc, 0x35ff, 100).kicks());
    assert_eq!(
        request_process_exit_locked(&mut proc, 0x35fe, 101),
        FatalExitPost::Posted,
    );
    assert_eq!(proc.pending_exit_code.load(Ordering::Acquire), 0x35fe);

    // A repost repairs a task that was re-parked by stale state and must kick.
    proc.state = ProcessState::Blocked;
    assert!(request_process_exit_locked(&mut proc, 0x35fd, 102).kicks());
    assert_eq!(proc.state, ProcessState::Ready);

    // Both lock-serialized race orders give fatal exit precedence over stop.
    proc.state = ProcessState::Blocked;
    proc.stopped = false;
    proc.pending_kill.store(false, Ordering::Release);
    assert!(try_mark_job_control_stopped_locked(&mut proc));
    assert!(request_process_exit_locked(&mut proc, 0x35fc, 103).kicks());
    assert!(!proc.stopped);
    assert!(!try_mark_job_control_stopped_locked(&mut proc));
    assert!(!proc.stopped);
    assert_eq!(proc.pending_exit_code.load(Ordering::Acquire), 0x35fc);

    for terminal in [ProcessState::Zombie, ProcessState::Terminated] {
        proc.state = terminal;
        proc.stopped = true;
        proc.pending_kill.store(false, Ordering::Release);
        proc.pending_exit_code.store(7, Ordering::Release);
        assert_eq!(
            request_process_exit_locked(&mut proc, 99, 200),
            FatalExitPost::None,
        );
        assert_eq!(proc.state, terminal);
        assert!(proc.stopped);
        assert!(!proc.pending_kill.load(Ordering::Acquire));
        assert_eq!(proc.pending_exit_code.load(Ordering::Acquire), 7);
    }
}

/// R115-1 FIX: Consume a pending cross-CPU exit request for the given PID.
///
/// Returns `Some(exit_code)` if an exit was requested, otherwise `None`.
/// Called from the syscall return path on the CPU that is actually running
/// the target thread, ensuring termination happens locally (no cross-CPU UAF).
pub fn take_pending_process_exit(pid: ProcessId) -> Option<i32> {
    let proc_arc = get_process(pid)?;
    let proc = proc_arc.lock();

    if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
        // Clear stale flag so it doesn't linger in diagnostics.
        proc.pending_kill.store(false, Ordering::Relaxed);
        return None;
    }

    // Swap the flag atomically; Acquire pairs with the Release store in
    // request_process_exit() to ensure we see the correct exit_code.
    if !proc.pending_kill.swap(false, Ordering::AcqRel) {
        return None;
    }

    Some(proc.pending_exit_code.load(Ordering::Acquire))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrqExitDefer {
    NoRequest,
    Retry,
    Queued,
}

/// RF178-35: transactionally move a pending fatal request into the fixed IRQ
/// termination queue. Contention or a full queue returns `Retry` without
/// consuming `pending_kill`; only `Queued` provisionally marks the PCB Zombie.
pub fn try_defer_pending_process_exit(pid: ProcessId) -> IrqExitDefer {
    let proc_arc = match try_get_process(pid) {
        None => return IrqExitDefer::Retry,
        Some(None) => return IrqExitDefer::NoRequest,
        Some(Some(proc_arc)) => proc_arc,
    };
    let mut proc = match proc_arc.try_lock() {
        Some(proc) => proc,
        None => return IrqExitDefer::Retry,
    };

    if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
        proc.pending_kill.store(false, Ordering::Relaxed);
        return IrqExitDefer::NoRequest;
    }
    if !proc.pending_kill.load(Ordering::Acquire) {
        return IrqExitDefer::NoRequest;
    }
    let exit_code = proc.pending_exit_code.load(Ordering::Acquire);
    if !defer_irq_terminate(pid, exit_code) {
        return IrqExitDefer::Retry;
    }

    // The queue's NONRUNNABLE claim already excludes scheduler admission.
    // Only after that claim succeeds may the IRQ path consume the request and
    // publish the provisional lifecycle state used by deferred teardown.
    proc.state = ProcessState::Zombie;
    proc.exit_code = Some(exit_code);
    proc.pending_kill.store(false, Ordering::Release);
    IrqExitDefer::Queued
}

/// 设置当前进程ID
///
/// R67-4 FIX: Writes to per-CPU storage to avoid cross-CPU races.
///
/// R91-1 FIX: Lock-free atomic store. Uses Relaxed ordering because this is
/// per-CPU data only written by the owning CPU's scheduler and read by the
/// same CPU's IRQ handler. No cross-CPU visibility is needed.
pub fn set_current_pid(pid: Option<ProcessId>) {
    let raw = pid.unwrap_or(0);
    CURRENT_PID.with(|current| current.store(raw, Ordering::Relaxed));
}

// ========== 进程凭证访问 (DAC支持) ==========

/// N2.4: Linux x86_64 POSIX capability bit numbers and validity mask.
pub const CAP_SETGID: u32 = 6;
pub const CAP_SETUID: u32 = 7;
pub const CAP_SETPCAP: u32 = 8;
pub const CAP_IPC_LOCK: u32 = 14;
pub const CAP_SYS_ADMIN: u32 = 21;
pub const CAP_LAST_CAP: u32 = 40;
pub const CAP_VALID_MASK: u64 = (1u64 << (CAP_LAST_CAP + 1)) - 1;

/// 进程凭证结构
#[derive(Debug)]
pub struct Credentials {
    pub uid: u32,
    pub gid: u32,
    pub euid: u32,
    pub egid: u32,
    /// N2.4: Saved set-user-ID and saved set-group-ID.
    pub suid: u32,
    pub sgid: u32,
    /// N2.4: Filesystem UID/GID (`setfsuid`/`setfsgid`).
    pub fsuid: u32,
    pub fsgid: u32,
    /// N2.4: Linux POSIX capability masks (bits `0..=CAP_LAST_CAP`).
    pub cap_effective: u64,
    pub cap_permitted: u64,
    pub cap_inheritable: u64,
    pub supplementary_groups: AdmittedVec<u32>,
}

impl Credentials {
    /// Construct credentials with matching real/effective/saved/fs IDs and
    /// standard Linux root/non-root default capability masks.
    pub fn with_ids(uid: u32, gid: u32, euid: u32, egid: u32) -> Self {
        let caps = if euid == 0 { CAP_VALID_MASK } else { 0 };
        Self {
            uid,
            gid,
            euid,
            egid,
            suid: euid,
            sgid: egid,
            fsuid: euid,
            fsgid: egid,
            cap_effective: caps,
            cap_permitted: caps,
            cap_inheritable: 0,
            supplementary_groups: AdmittedVec::new(HeapClass::CoreProcess),
        }
    }

    /// Fallibly clone an existing `Credentials` including supplementary groups
    /// and N2.4 saved/fs IDs and Linux capability masks.
    pub fn try_clone_from(src: &Self) -> Result<Self, mm::AdmittedAllocError> {
        let supplementary_groups =
            AdmittedVec::try_copy_from_slice(HeapClass::CoreProcess, &src.supplementary_groups)?;
        Ok(Self {
            uid: src.uid,
            gid: src.gid,
            euid: src.euid,
            egid: src.egid,
            suid: src.suid,
            sgid: src.sgid,
            fsuid: src.fsuid,
            fsgid: src.fsgid,
            cap_effective: src.cap_effective,
            cap_permitted: src.cap_permitted,
            cap_inheritable: src.cap_inheritable,
            supplementary_groups,
        })
    }

    /// True if the effective Linux capability bit `cap` is currently raised.
    #[inline]
    pub const fn has_cap(&self, cap: u32) -> bool {
        cap <= CAP_LAST_CAP && (self.cap_effective & (1u64 << cap)) != 0
    }

    /// Linux `cap_emulate_setxuid`: update capability sets when transitioning
    /// UIDs across root (0) / non-root boundaries.
    pub fn apply_uid_cap_transition(&mut self, old_uid: u32, old_euid: u32, old_suid: u32) {
        let had_root = old_uid == 0 || old_euid == 0 || old_suid == 0;
        let has_root = self.uid == 0 || self.euid == 0 || self.suid == 0;
        if had_root && !has_root {
            self.cap_permitted = 0;
            self.cap_effective = 0;
        } else if old_euid == 0 && self.euid != 0 {
            self.cap_effective = 0;
        } else if old_euid != 0 && self.euid == 0 {
            self.cap_effective = self.cap_permitted;
        }
    }
}

/// N2.4: Full copyable snapshot of a process's POSIX IDs and capability sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FullCredentialsSnapshot {
    pub uid: u32,
    pub gid: u32,
    pub euid: u32,
    pub egid: u32,
    pub suid: u32,
    pub sgid: u32,
    pub fsuid: u32,
    pub fsgid: u32,
    pub cap_effective: u64,
    pub cap_permitted: u64,
    pub cap_inheritable: u64,
}

impl FullCredentialsSnapshot {
    pub fn from_creds(c: &Credentials) -> Self {
        Self {
            uid: c.uid,
            gid: c.gid,
            euid: c.euid,
            egid: c.egid,
            suid: c.suid,
            sgid: c.sgid,
            fsuid: c.fsuid,
            fsgid: c.fsgid,
            cap_effective: c.cap_effective,
            cap_permitted: c.cap_permitted,
            cap_inheritable: c.cap_inheritable,
        }
    }
}

/// R186-18: credentials and their mutation generation share one Arc identity.
///
/// `CLONE_THREAD` siblings already share the credential lock; keeping the
/// generation in the same object ensures a mutation by any sibling invalidates
/// every opener's snapshot. Writers publish the generation after a successful
/// mutation while still holding the write lock. Final authorization snapshots
/// take the read lock before checking the generation, so they cannot observe new
/// credentials paired with the old generation.
#[derive(Debug)]
pub struct SharedCredentials {
    /// Serializes credential-changing transactions against both ordinary
    /// credential readers and authorization spans that include side effects
    /// outside the credential lock (for example VFS create/truncate).
    authorization_state: AtomicUsize,
    credentials: RwLock<Credentials>,
    generation: AtomicU64,
}

pub(crate) enum CredentialMutation<T> {
    Changed(T),
    Unchanged(T),
}

impl SharedCredentials {
    const AUTH_READER: usize = 2;
    const AUTH_WRITER: usize = 1;
    const AUTH_SPIN_BUDGET: u32 = 64;

    #[inline]
    fn wait_for_authorization_turn(spins: &mut u32) {
        if *spins < Self::AUTH_SPIN_BUDGET {
            *spins += 1;
            core::hint::spin_loop();
        } else {
            *spins = 0;
            crate::scheduler_hook::force_reschedule();
        }
    }

    pub fn new(credentials: Credentials) -> Self {
        Self {
            authorization_state: AtomicUsize::new(0),
            credentials: RwLock::new(credentials),
            generation: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    #[inline]
    fn publish_mutation(&self) {
        // lint-fetch-add: allow - generation counter, wrapping is safe
        self.generation.fetch_add(1, Ordering::Release);
        bump_syscall_slow_event_seq();
        bump_fs_ctx_mutation_seq();
    }

    /// Add one reader unit unless a writer has claimed admission.
    ///
    /// GAP-5 thread-soak fix: a failed compare-exchange means only that the
    /// word changed: another reader came or went (retry), or a writer claimed
    /// (the next pass sees the bit and fails). A single attempt failed on
    /// reader-reader races, and since a thread group shares one identity and
    /// every LSM-checked syscall reads it, a sibling's syscall could make this
    /// task's FUTEX_REQUEUE fail with EPERM (musl ignores the result, so its
    /// waiter slept forever) or its clone fail with EAGAIN.
    fn try_admit_reader(&self) -> bool {
        let mut state = self.authorization_state.load(Ordering::Acquire);
        loop {
            if state & Self::AUTH_WRITER != 0 {
                return false;
            }
            let next = state
                .checked_add(Self::AUTH_READER)
                .expect("credential reader count overflow");
            match self.authorization_state.compare_exchange_weak(
                state,
                next,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(observed) => state = observed,
            }
        }
    }

    fn try_acquire_read_admission(&self) -> Option<CredentialReadAdmission<'_>> {
        // Build the admission only once a unit is held: dropping it releases
        // one, so an eagerly built value would release a unit never taken.
        if self.try_admit_reader() {
            Some(CredentialReadAdmission { identity: self })
        } else {
            None
        }
    }

    /// Nonblocking read-only access for lock-held and recovery paths. Ordinary
    /// readers participate in the same writer-fair admission gate as long-lived
    /// authorization tokens; once a writer claims admission, callers fail
    /// closed and may retry without yielding under an outer PCB/VFS lock.
    #[inline]
    pub fn try_read(&self) -> Option<CredentialReadGuard<'_>> {
        let admission = self.try_acquire_read_admission()?;
        let credentials = self.credentials.try_read()?;
        Some(CredentialReadGuard {
            credentials,
            _admission: admission,
        })
    }

    /// Begin an owned authorization span. Runtime credential writers cannot
    /// enter until every returned token is dropped.
    pub fn begin_authorization(self: &Arc<Self>) -> CredentialAuthorization {
        let mut spins = 0;
        loop {
            let state = self.authorization_state.load(Ordering::Acquire);
            if state & Self::AUTH_WRITER != 0 {
                Self::wait_for_authorization_turn(&mut spins);
                continue;
            }
            let next = state
                .checked_add(Self::AUTH_READER)
                .expect("credential authorization reader count overflow");
            if self
                .authorization_state
                .compare_exchange_weak(state, next, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return CredentialAuthorization {
                    identity: Arc::clone(self),
                };
            }
        }
    }

    /// Nonblocking admission for callers that cannot yield because they
    /// already hold an outer transaction lock. A queued writer wins; callers
    /// fail closed and may retry the syscall.
    pub fn try_begin_authorization(self: &Arc<Self>) -> Option<CredentialAuthorization> {
        self.try_admit_reader().then(|| CredentialAuthorization {
            identity: Arc::clone(self),
        })
    }

    /// Hosted cross-crate regression seam: pause after the real writer claim
    /// and cancel it on return, without ever mutating the credential payload.
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    pub fn with_hosted_pending_writer<T>(&self, body: impl FnOnce() -> T) -> T {
        struct Cancel<'a>(&'a SharedCredentials);
        impl Drop for Cancel<'_> {
            fn drop(&mut self) {
                let old = self
                    .0
                    .authorization_state
                    .fetch_and(!SharedCredentials::AUTH_WRITER, Ordering::Release);
                assert_ne!(old & SharedCredentials::AUTH_WRITER, 0);
            }
        }
        assert!(CredentialMutationGuard::try_claim(self));
        let _cancel = Cancel(self);
        body()
    }

    /// Hosted cross-crate regression seam: mutate credentials directly on a test PCB.
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    pub fn hosted_mutate_credentials(&self, body: impl FnOnce(&mut Credentials)) {
        let mut guard = self.credentials.write();
        body(&mut guard);
        self.publish_mutation();
    }

    pub(crate) fn mutate<T>(
        &self,
        mutation: impl FnOnce(&mut Credentials) -> Result<CredentialMutation<T>, CredentialsError>,
    ) -> Result<T, CredentialsError> {
        let _operation = CredentialMutationGuard::acquire(self);
        let mut credentials = self.credentials.write();
        match mutation(&mut credentials)? {
            CredentialMutation::Changed(value) => {
                self.publish_mutation();
                Ok(value)
            }
            CredentialMutation::Unchanged(value) => Ok(value),
        }
    }

    /// Replace credentials before the PCB is published. This is construction,
    /// not a runtime authorization transition, so the initial generation stays
    /// at zero. The assertion prevents accidental use on a live identity.
    fn replace_unpublished(&self, credentials: Credentials) {
        let _operation = CredentialMutationGuard::acquire(self);
        assert_eq!(
            self.generation(),
            0,
            "credential identity replacement attempted after runtime mutation"
        );
        *self.credentials.write() = credentials;
    }

    /// Scrub and reset a uniquely owned credential handle back to clean
    /// nobody defaults (`generation == 0`) before parking its PCB in the
    /// recycle pool.
    fn reset_for_recycle(&self) {
        self.authorization_state.store(0, Ordering::Release);
        *self.credentials.write() = Credentials::with_ids(65534, 65534, 65534, 65534);
        self.generation.store(0, Ordering::Release);
        bump_syscall_slow_event_seq();
        bump_fs_ctx_mutation_seq();
    }
}

/// Owned proof that one exact credential identity cannot mutate for the
/// lifetime of an authorization/publication transaction.
pub struct CredentialAuthorization {
    identity: Arc<SharedCredentials>,
}

struct CredentialReadAdmission<'a> {
    identity: &'a SharedCredentials,
}

impl Drop for CredentialReadAdmission<'_> {
    fn drop(&mut self) {
        let previous = self
            .identity
            .authorization_state
            .fetch_sub(SharedCredentials::AUTH_READER, Ordering::Release);
        assert!(previous >= SharedCredentials::AUTH_READER);
    }
}

/// Composite ordinary credential reader. Field order is intentional: Rust
/// drops the RwLock guard before the admission unit, so a queued writer can
/// never enter the underlying write lock while this read guard remains live.
pub struct CredentialReadGuard<'a> {
    credentials: spin::RwLockReadGuard<'a, Credentials>,
    _admission: CredentialReadAdmission<'a>,
}

impl core::ops::Deref for CredentialReadGuard<'_> {
    type Target = Credentials;

    fn deref(&self) -> &Self::Target {
        &self.credentials
    }
}

pub struct CapabilityTableAuthority {
    table: Arc<CapTable>,
}

pub(crate) struct CapabilityTableInheritance {
    table: Arc<CapTable>,
}

impl CredentialAuthorization {
    #[inline]
    pub fn read(&self) -> spin::RwLockReadGuard<'_, Credentials> {
        // This token already owns one reader unit. Reopening admission here
        // could deadlock behind a queued writer that is waiting for this exact
        // authorization span to complete.
        self.identity.credentials.read()
    }

    #[inline]
    fn matches(&self, identity: &Arc<SharedCredentials>) -> bool {
        Arc::ptr_eq(&self.identity, identity)
    }

    /// Derive a nested token without reopening reader admission. A queued
    /// writer may already own the odd pending bit, but the existing token proves
    /// mutation cannot start until both reader units are released.
    pub fn derive(&self) -> Self {
        let mut state = self.identity.authorization_state.load(Ordering::Acquire);
        loop {
            assert!(state >= SharedCredentials::AUTH_READER);
            let next = state
                .checked_add(SharedCredentials::AUTH_READER)
                .expect("credential authorization reader count overflow");
            match self.identity.authorization_state.compare_exchange_weak(
                state,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => state = observed,
            }
        }
        Self {
            identity: Arc::clone(&self.identity),
        }
    }
}

impl Drop for CredentialAuthorization {
    fn drop(&mut self) {
        let previous = self
            .identity
            .authorization_state
            .fetch_sub(SharedCredentials::AUTH_READER, Ordering::Release);
        assert!(previous >= SharedCredentials::AUTH_READER);
    }
}

struct CredentialMutationGuard<'a> {
    identity: &'a SharedCredentials,
}

impl<'a> CredentialMutationGuard<'a> {
    /// Set the writer bit unless another writer owns it. Reader churn cannot
    /// fail the claim, so a writer is not starved by busy sibling threads.
    fn try_claim(identity: &'a SharedCredentials) -> bool {
        identity
            .authorization_state
            .fetch_or(SharedCredentials::AUTH_WRITER, Ordering::AcqRel)
            & SharedCredentials::AUTH_WRITER
            == 0
    }

    fn acquire(identity: &'a SharedCredentials) -> Self {
        let mut spins = 0;
        loop {
            if Self::try_claim(identity) {
                break;
            }
            SharedCredentials::wait_for_authorization_turn(&mut spins);
        }

        // Owning the odd bit closes reader admission. Drain readers that
        // linearized before the writer claim; no later reader can barge.
        while identity.authorization_state.load(Ordering::Acquire) != SharedCredentials::AUTH_WRITER
        {
            SharedCredentials::wait_for_authorization_turn(&mut spins);
        }
        Self { identity }
    }
}

impl Drop for CredentialMutationGuard<'_> {
    fn drop(&mut self) {
        let previous = self.identity.authorization_state.swap(0, Ordering::Release);
        assert_eq!(previous, SharedCredentials::AUTH_WRITER);
    }
}

/// LEAD-KSTACK-WINDOW-1: every PID's kernel-stack slot, at no slide, the
/// smallest slide and the largest, lies inside the kernel-stack region and in
/// one of its PDPT entries; the first slot past the region is refused.
#[cfg(test)]
mod kstack_layout_tests {
    use super::*;

    fn pdpt_index(addr: u64) -> u64 {
        (addr >> 30) & 0x1ff
    }

    #[test]
    fn lead_kstack_window_1_every_slot_stays_in_the_region() {
        let first_entry = pdpt_index(mm::KSTACK_REGION_BASE);
        let last_entry = pdpt_index(mm::KSTACK_REGION_END - 1);
        assert_eq!((first_entry, last_entry), (506, 507));
        for slide in [0, 2 * 1024 * 1024, security::KSTACK_MAX_SLIDE] {
            for pid in 0..=PID_MAX {
                let (bottom, top) = kernel_stack_slot_at(pid, slide)
                    .unwrap_or_else(|e| panic!("pid {pid} slide {slide:#x}: {e:?}"));
                let guard = bottom.as_u64() - KSTACK_GUARD_PAGES as u64 * PAGE_SIZE;
                let top = top.as_u64();
                assert!(
                    guard >= mm::KSTACK_REGION_BASE && top <= mm::KSTACK_REGION_END,
                    "pid {pid} slide {slide:#x}: [{guard:#x}, {top:#x}) leaves the region"
                );
                for entry in [pdpt_index(guard), pdpt_index(top - 1)] {
                    assert!((first_entry..=last_entry).contains(&entry));
                }
            }
        }
        assert!(kernel_stack_slot_at(MAX_PID, security::KSTACK_MAX_SLIDE).is_ok());
        assert!(matches!(
            kernel_stack_slot_at(MAX_PID + 1, security::KSTACK_MAX_SLIDE),
            Err(KernelStackError::AddressOverflow)
        ));
        use x86_64::structures::paging::{page_table::PageTableEntry, PageTableFlags as F};
        let mut entry = PageTableEntry::new();
        let ready = crate::fork::kernel_stack_pdpt_entry_ready;
        for addr in [0, 1 << 30] {
            entry.set_addr(PhysAddr::new(addr), F::PRESENT | F::WRITABLE);
            assert!(!ready(&entry), "unreachable directory must fail closed");
        }
        entry.set_addr(PhysAddr::new(0x1000), F::PRESENT | F::WRITABLE);
        assert!(ready(&entry));
        for bad in [
            F::PRESENT,
            F::PRESENT | F::WRITABLE | F::USER_ACCESSIBLE,
            F::PRESENT | F::WRITABLE | F::HUGE_PAGE,
        ] {
            entry.set_flags(bad);
            assert!(!ready(&entry));
        }
    }
}

#[cfg(test)]
mod standard_fd_tests {
    use super::*;

    fn fixture() -> Process {
        mm::publish_heap_budgets();
        Process::new(0x004005, 1, String::from("standard-fd-test"), 120)
    }

    #[test]
    fn ksa013_nofile_bounds_numbers_and_preserves_existing_entries() {
        let mut process = fixture();
        process.initialize_standard_fds().unwrap();
        process.rlimits[RLIMIT_NOFILE].rlim_cur = 2;
        assert_eq!(process.effective_fd_limit(), 2);
        assert!(process.reserve_fd().is_none());
        assert_eq!(process.get_fd(2).unwrap().status_flags(), Ok(1));
        drop(process.remove_fd(0).unwrap());
        let reserved = process.reserve_fd_from_with_cloexec(0, true).unwrap();
        assert_eq!(reserved, 0);
        assert!(process.reserve_fd().is_none());
        assert!(process.cancel_fd_reservation(reserved));
        assert!(process.reserve_fd_from_with_cloexec(2, false).is_none());
        process.rlimits[RLIMIT_NOFILE].rlim_cur = 0;
        assert!(process.reserve_fd().is_none());
        process.rlimits[RLIMIT_NOFILE].rlim_cur = u64::MAX;
        assert_eq!(process.effective_fd_limit(), MAX_FD);
        for fd in [1, 2] {
            drop(process.remove_fd(fd).unwrap());
        }
        assert_eq!(process.total_fd_charge_count(), 0);
    }

    #[test]
    fn ksa013_reserved_commit_survives_lowering_but_new_replacement_does_not() {
        let mut process = fixture();
        let fd = process.reserve_fd_from_with_cloexec(10, true).unwrap();
        assert_eq!(fd, 10);
        let descriptor =
            FileDescriptor::try_new(ConsoleFile { readable: true }, HeapClass::CoreProcess)
                .unwrap();
        process.rlimits[RLIMIT_NOFILE].rlim_cur = 1;
        process.commit_reserved_fd(fd, descriptor);
        assert_eq!(process.get_fd(fd).unwrap().status_flags(), Ok(0));
        assert!(process.files.lock().cloexec_fds.contains(&fd));
        let before = process.total_fd_charge_count();
        for target in [1, 10, MAX_FD, i32::MAX, -1] {
            let rejected =
                FileDescriptor::try_new(ConsoleFile { readable: false }, HeapClass::CoreProcess)
                    .unwrap();
            drop(process.replace_fd_charged(target, rejected).unwrap_err());
            assert_eq!(process.total_fd_charge_count(), before);
            assert_eq!(process.get_fd(fd).unwrap().status_flags(), Ok(0));
            assert!(process.files.lock().cloexec_fds.contains(&fd));
        }
        let low = process.get_fd(fd).unwrap().try_clone_box().unwrap();
        assert_eq!(process.allocate_fd(low).unwrap(), 0);
        assert!(process.reserve_fd().is_none());
        for fd in [0, 10] {
            drop(process.remove_fd(fd).unwrap());
        }
        assert_eq!(process.total_fd_charge_count(), 0);
    }

    #[test]
    fn ksa011_stale_children_keep_incomplete_table_fallback() {
        let mut process = fixture();
        process.children.try_reserve(1).unwrap();
        process.children.push_reserved(1234).unwrap();
        process.children_incomplete = true;
        assert!(process.prune_stale_wait_children(&[1234]));
        assert!(process.children.is_empty());
        assert!(process.children_incomplete);
        process.children_incomplete = false;
        assert!(!process.prune_stale_wait_children(&[]));
    }

    #[test]
    fn ksa012_locked_job_control_preserves_generation_and_operation_order() {
        let mut process = fixture();
        let (pid, generation) = (process.pid, process.generation);
        process.state = ProcessState::Ready;
        assert!(try_mark_job_control_stopped_locked(&mut process));
        assert!(resume_job_control_locked(&mut process, pid, generation));
        assert!(!process.stopped);
        assert!(try_mark_job_control_stopped_locked(&mut process));
        assert!(process.stopped); // CONT followed by STOP stays stopped.
        assert!(!resume_job_control_locked(
            &mut process,
            pid,
            generation.wrapping_add(1)
        ));
        assert!(process.stopped);
        process.pending_kill.store(true, Ordering::Release);
        assert!(!try_mark_job_control_stopped_locked(&mut process));
    }

    #[test]
    fn ksa012_resume_preserves_blocked_wait_unless_signal_is_actionable() {
        let mut process = fixture();
        let (pid, generation) = (process.pid, process.generation);
        let signal = crate::signal::Signal::SIGTERM;
        process.state = ProcessState::Blocked;
        process.stopped = true;
        process.pending_signals.set(signal);
        process.blocked = signal.bit();
        assert!(!resume_job_control_locked(&mut process, pid, generation));
        assert_eq!(process.state, ProcessState::Blocked);
        assert!(!process.stopped);
        process.stopped = true;
        process.blocked = 0;
        assert!(resume_job_control_locked(&mut process, pid, generation));
        assert_eq!(process.state, ProcessState::Ready);
        assert!(!process.stopped);
    }

    #[test]
    fn ksa012_stop_barrier_covers_ready_on_cpu_and_fatal_after_continue() {
        let mut process = fixture();
        let (pid, generation) = (process.pid, process.generation);
        process.on_cpu.store(true, Ordering::Release);
        for state in [
            ProcessState::Running,
            ProcessState::Ready,
            ProcessState::Blocked,
            ProcessState::Sleeping,
            ProcessState::Stopped,
        ] {
            process.state = state;
            process.stopped = true;
            assert_eq!(
                stop_barrier_state(&process, pid, generation),
                StopBarrierState::Wait
            );
            assert_eq!(process.state, state);
        }
        process.state = ProcessState::Ready;
        process.stopped = false;
        assert_eq!(
            stop_barrier_state(&process, pid, generation),
            StopBarrierState::Resumed
        );
        process.pending_exit_code.store(137, Ordering::Relaxed);
        process.pending_kill.store(true, Ordering::Release);
        assert_eq!(
            stop_barrier_state(&process, pid, generation),
            StopBarrierState::Fatal(137)
        );
        process.stopped = true;
        assert_eq!(
            stop_barrier_state(&process, pid, generation),
            StopBarrierState::Fatal(137)
        );
    }

    #[test]
    fn ksa005_bootstrap_close_and_lowest_free_reservation() {
        let mut process = fixture();
        process.initialize_standard_fds().unwrap();
        assert_eq!(process.total_fd_charge_count(), 3);
        for fd in 0..3 {
            let console = *process
                .get_fd(fd)
                .unwrap()
                .as_any()
                .downcast_ref::<ConsoleFile>()
                .unwrap();
            assert_eq!(console.readable, fd == 0);
        }
        drop(process.remove_fd(0).unwrap());
        let reserved = process.reserve_fd().unwrap();
        assert_eq!(reserved, 0);
        assert!(process.get_fd(0).is_none());
        assert!(process.remove_fd(0).is_none());
        let descriptor =
            FileDescriptor::try_new(ConsoleFile { readable: false }, HeapClass::CoreProcess)
                .unwrap();
        drop(process.replace_fd_charged(0, descriptor).unwrap_err());
        assert!(process.cancel_fd_reservation(reserved));
        let copy = process.get_fd(1).unwrap().try_clone_box().unwrap();
        assert_eq!(process.allocate_fd(copy).unwrap(), 0);
        for fd in 0..3 {
            drop(process.remove_fd(fd).unwrap());
        }
        assert_eq!(process.total_fd_charge_count(), 0);
        assert!(process.get_fd(0).is_none());
    }

    #[test]
    fn ksa005_bootstrap_admission_failure_is_atomic() {
        let mut process = fixture();
        process.set_cgroup_id(u64::MAX);
        assert!(process.initialize_standard_fds().is_err());
        assert!(process.files.lock().fd_table.is_empty());
        assert_eq!(process.total_fd_charge_count(), 0);
        assert_eq!(process.next_available_fd_from(0), Some(0));
        process.set_cgroup_id(0);
        process.initialize_standard_fds().unwrap();
        for fd in 0..3 {
            drop(process.remove_fd(fd).unwrap());
        }
    }

    #[test]
    fn gap5_fd_charge_owner_follows_membership() {
        let mut process = fixture();
        assert_eq!(process.fd_charge_cgroup(), process.cgroup_id);
        process.set_cgroup_id(u64::MAX);
        assert_eq!(process.fd_charge_cgroup(), u64::MAX);
        process.set_cgroup_id(0);
        process.initialize_standard_fds().unwrap();
        assert_eq!(process.fd_charge_cgroup(), 0);
        assert_eq!(process.total_fd_charge_count(), 3);
        for fd in 0..3 {
            drop(process.remove_fd(fd).unwrap());
        }
        assert_eq!(process.total_fd_charge_count(), 0);
    }

    #[test]
    fn gap5_shared_fd_table_is_one_table_with_one_charge() {
        let mut first = fixture();
        let mut second = fixture();
        first.initialize_standard_fds().unwrap();
        // CLONE_FILES: the second task takes the first one's table.
        first.files.lock().add_owner();
        second.files = Arc::clone(&first.files);
        assert_eq!(first.files.lock().owners(), 2);

        // A descriptor opened by one task is visible to, and closable by, the other.
        let copy = first.get_fd(0).unwrap().try_clone_box().unwrap();
        let fd = second.allocate_fd(copy).unwrap();
        assert_eq!(fd, 3);
        assert!(first.get_fd(fd).is_some());
        assert_eq!(first.total_fd_charge_count(), 4);
        assert_eq!(second.total_fd_charge_count(), 4);
        drop(first.remove_fd(fd).unwrap());
        assert!(second.get_fd(fd).is_none());
        assert_eq!(second.total_fd_charge_count(), 3);

        // Only the last owner tears the table down.
        assert!(!first.files.lock().release_owner());
        assert_eq!(second.files.lock().owners(), 1);
        assert!(second.files.lock().release_owner());
        second.files.lock().add_owner();
        for fd in 0..3 {
            drop(second.remove_fd(fd).unwrap());
        }
        assert_eq!(second.total_fd_charge_count(), 0);
    }

    #[test]
    fn gap5_fd_charge_conserved_across_copy_drop_and_rollback() {
        let mut parent = fixture();
        parent.initialize_standard_fds().unwrap();
        assert_eq!(parent.total_fd_charge_count(), 3);

        // Copy: the child table is charged independently of the parent's.
        let mut child = fixture();
        for fd in 0..3 {
            let cloned = parent.get_fd(fd).unwrap().try_clone_box().unwrap();
            assert!(child
                .replace_fd_charged_with_cloexec(fd, cloned, false)
                .unwrap()
                .is_none());
        }
        assert_eq!(child.total_fd_charge_count(), 3);
        assert_eq!(parent.total_fd_charge_count(), 3);

        // Drop: closing the child's descriptors leaves the parent's charge intact.
        for fd in 0..3 {
            drop(child.remove_fd(fd).unwrap());
        }
        assert_eq!(child.total_fd_charge_count(), 0);
        assert_eq!(parent.total_fd_charge_count(), 3);

        // Rollback of a partial copy (failed clone) returns to baseline.
        let mut failed = fixture();
        for fd in 0..2 {
            let cloned = parent.get_fd(fd).unwrap().try_clone_box().unwrap();
            assert!(failed
                .replace_fd_charged_with_cloexec(fd, cloned, false)
                .unwrap()
                .is_none());
        }
        assert_eq!(failed.total_fd_charge_count(), 2);
        for fd in 0..2 {
            drop(failed.remove_fd(fd).unwrap());
        }
        assert_eq!(failed.total_fd_charge_count(), 0);
        assert_eq!(parent.total_fd_charge_count(), 3);
    }

    #[test]
    fn ksa005_duplicate_inheritance_and_cloexec_are_per_descriptor() {
        let mut parent = fixture();
        parent.initialize_standard_fds().unwrap();
        let copy = parent.get_fd(0).unwrap().try_clone_box().unwrap();
        drop(
            parent
                .replace_fd_charged_with_cloexec(1, copy, true)
                .unwrap(),
        );
        let copy = parent.get_fd(1).unwrap().try_clone_box().unwrap();
        let duplicate = parent.allocate_fd(copy).unwrap();
        assert_eq!(duplicate, 3);
        assert!(!parent.files.lock().cloexec_fds.contains(&duplicate));
        drop(parent.remove_fd(2).unwrap());

        let mut child = fixture();
        assert!(child.files.lock().fd_table.is_empty());
        let mut snapshot = Vec::new();
        {
            let parent_files = parent.files.lock();
            for (&fd, descriptor) in parent_files.fd_table.iter() {
                let cloned = descriptor.try_clone_box().unwrap();
                snapshot.push((fd, cloned, parent_files.cloexec_fds.contains(&fd)));
            }
        }
        for (fd, cloned, cloexec) in snapshot {
            assert!(child
                .replace_fd_charged_with_cloexec(fd, cloned, cloexec)
                .unwrap()
                .is_none());
        }
        assert!(child.get_fd(2).is_none());
        let mut removed = Vec::with_capacity(child.files.lock().cloexec_fds.len());
        assert_eq!(child.take_cloexec_fds_into(&mut removed), 1);
        drop(removed);
        assert!(child.get_fd(1).is_none());
        assert!(
            child
                .get_fd(duplicate)
                .unwrap()
                .as_any()
                .downcast_ref::<ConsoleFile>()
                .unwrap()
                .readable
        );
        assert!(parent.get_fd(1).is_some());
        for fd in [0, 1, duplicate] {
            drop(parent.remove_fd(fd).unwrap());
        }
        for fd in [0, duplicate] {
            drop(child.remove_fd(fd).unwrap());
        }
        assert_eq!(parent.total_fd_charge_count(), 0);
        assert_eq!(child.total_fd_charge_count(), 0);
    }
}

#[cfg(test)]
mod credential_gate_tests {
    use super::*;

    fn test_identity() -> SharedCredentials {
        SharedCredentials::new(Credentials::with_ids(1000, 1000, 1000, 1000))
    }

    #[test]
    fn rf186_credential_writer_claim_blocks_ordinary_reader_barging() {
        let identity = test_identity();
        let reader = identity.try_read().expect("initial ordinary reader");
        assert_eq!(
            identity.authorization_state.load(Ordering::Acquire),
            SharedCredentials::AUTH_READER
        );

        assert!(CredentialMutationGuard::try_claim(&identity));
        assert_eq!(
            identity.authorization_state.load(Ordering::Acquire),
            SharedCredentials::AUTH_READER | SharedCredentials::AUTH_WRITER
        );
        assert!(identity.try_read().is_none());

        drop(reader);
        assert_eq!(
            identity.authorization_state.load(Ordering::Acquire),
            SharedCredentials::AUTH_WRITER
        );
        drop(CredentialMutationGuard {
            identity: &identity,
        });
        assert_eq!(identity.authorization_state.load(Ordering::Acquire), 0);
    }

    #[test]
    fn rf186_derived_authorization_accounts_behind_pending_writer() {
        let identity = Arc::new(test_identity());
        let authorization = identity.begin_authorization();
        let derived = authorization.derive();
        assert_eq!(
            identity.authorization_state.load(Ordering::Acquire),
            SharedCredentials::AUTH_READER * 2
        );

        assert!(CredentialMutationGuard::try_claim(&identity));
        assert!(identity.try_begin_authorization().is_none());
        drop(derived);
        assert_eq!(
            identity.authorization_state.load(Ordering::Acquire),
            SharedCredentials::AUTH_READER | SharedCredentials::AUTH_WRITER
        );
        drop(authorization);
        assert_eq!(
            identity.authorization_state.load(Ordering::Acquire),
            SharedCredentials::AUTH_WRITER
        );
        drop(CredentialMutationGuard {
            identity: identity.as_ref(),
        });
    }

    #[test]
    fn gap5_concurrent_readers_never_fail_admission_without_a_writer() {
        extern crate std;
        use std::sync::Barrier;
        use std::thread;

        const READERS: usize = 4;
        const ROUNDS: usize = 20_000;
        let identity = Arc::new(test_identity());
        let start = Arc::new(Barrier::new(READERS));
        let workers: Vec<_> = (0..READERS)
            .map(|_| {
                let identity = Arc::clone(&identity);
                let start = Arc::clone(&start);
                thread::spawn(move || {
                    start.wait();
                    for _ in 0..ROUNDS {
                        assert_eq!(identity.try_read().expect("ordinary reader").uid, 1000);
                        drop(identity.try_begin_authorization().expect("authorization"));
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(identity.authorization_state.load(Ordering::Acquire), 0);
    }

    #[test]
    fn gap5_writer_claim_excludes_concurrent_readers() {
        extern crate std;
        use std::sync::Barrier;
        use std::thread;

        const READERS: usize = 3;
        const WRITERS: usize = 2;
        const ROUNDS: usize = 5_000;
        let identity = Arc::new(test_identity());
        let readers_inside = Arc::new(AtomicUsize::new(0));
        let writer_inside = Arc::new(AtomicBool::new(false));
        let start = Arc::new(Barrier::new(READERS + WRITERS));
        let mut workers = Vec::new();
        for index in 0..READERS + WRITERS {
            let identity = Arc::clone(&identity);
            let readers_inside = Arc::clone(&readers_inside);
            let writer_inside = Arc::clone(&writer_inside);
            let start = Arc::clone(&start);
            workers.push(thread::spawn(move || {
                start.wait();
                for _ in 0..ROUNDS {
                    if index < WRITERS {
                        // `acquire` without its scheduler yield.
                        while !CredentialMutationGuard::try_claim(&identity) {
                            core::hint::spin_loop();
                        }
                        while identity.authorization_state.load(Ordering::Acquire)
                            != SharedCredentials::AUTH_WRITER
                        {
                            core::hint::spin_loop();
                        }
                        let guard = CredentialMutationGuard {
                            identity: &identity,
                        };
                        assert!(!writer_inside.swap(true, Ordering::SeqCst));
                        assert_eq!(readers_inside.load(Ordering::SeqCst), 0);
                        writer_inside.store(false, Ordering::SeqCst);
                        drop(guard);
                    } else if let Some(reader) = identity.try_read() {
                        // lint-fetch-add: allow (test occupancy counter)
                        readers_inside.fetch_add(1, Ordering::SeqCst);
                        assert!(!writer_inside.load(Ordering::SeqCst));
                        readers_inside.fetch_sub(1, Ordering::SeqCst);
                        drop(reader);
                    }
                }
            }));
        }
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(identity.authorization_state.load(Ordering::Acquire), 0);
    }
}

/// Allocation-free scalar credential snapshot used by authorization callers.
#[derive(Debug, Clone, Copy)]
pub struct CredentialIds {
    pub uid: u32,
    pub gid: u32,
    pub euid: u32,
    pub egid: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialsError {
    NoCurrentProcess,
    PermissionDenied,
    TooManyGroups,
    OutOfMemory,
}

/// Single-lock snapshot of `(pid, tgid, credentials)` for LSM subjects.
#[derive(Debug, Clone, Copy)]
pub struct ProcessSubjectSnapshot {
    pub pid: ProcessId,
    pub tgid: ProcessId,
    pub creds: CredentialIds,
}

/// Read `(pid, tgid, credentials)` for the current process under one
/// `get_process` + `PCB` lock (avoiding holding `PROCESS_TABLE` across `PCB`
/// and avoiding the double-lookup in `current_credentials` + `current_tgid`).
pub fn current_subject_snapshot() -> Option<ProcessSubjectSnapshot> {
    let pid = current_pid()?;
    let proc_arc = get_process(pid)?;
    let proc = proc_arc.lock();
    let creds = proc.credentials.try_read()?;
    Some(ProcessSubjectSnapshot {
        pid,
        tgid: proc.tgid,
        creds: CredentialIds {
            uid: creds.uid,
            gid: creds.gid,
            euid: creds.euid,
            egid: creds.egid,
        },
    })
}

/// 获取当前进程的完整 N2.4 凭证快照（含 suid/sgid/fsuid/fsgid 与 Linux 能力位）。
pub fn current_full_credentials() -> Option<FullCredentialsSnapshot> {
    let pid = current_pid()?;
    let proc_arc = get_process(pid)?;
    let proc = proc_arc.lock();
    let creds = proc.credentials.try_read()?;
    Some(FullCredentialsSnapshot::from_creds(&creds))
}

/// 获取当前进程的共享凭证 Arc（在无锁环境下执行 `SharedCredentials::mutate`）。
pub(crate) fn current_shared_credentials() -> Option<Arc<SharedCredentials>> {
    let pid = current_pid()?;
    let proc_arc = get_process(pid)?;
    let proc = proc_arc.lock();
    Some(Arc::clone(&proc.credentials))
}

/// 获取当前进程的凭证
///
/// R39-3 FIX: 从共享凭证结构读取，线程间共享
/// 返回 None 如果没有当前进程
pub fn current_credentials() -> Option<CredentialIds> {
    let pid = current_pid()?;
    let proc_arc = get_process(pid)?;
    let proc = proc_arc.lock();
    let creds = proc.credentials.try_read()?;
    Some(CredentialIds {
        uid: creds.uid,
        gid: creds.gid,
        euid: creds.euid,
        egid: creds.egid,
    })
}

/// GAP-5 G8: the current task's thread-group id (its pid for a lone task).
/// The PCB is locked after the table is released: LSM hooks call this from
/// many paths, and holding the table while waiting for a live task's PCB
/// deadlocks against any PCB -> PROCESS_TABLE nesting.
pub fn current_tgid() -> Option<ProcessId> {
    let pid = current_pid()?;
    let tgid = get_process(pid)?.lock().tgid;
    Some(tgid)
}

/// 获取当前进程的有效用户ID
pub fn current_euid() -> Option<u32> {
    current_credentials().map(|c| c.euid)
}

/// R133-1 FIX: 获取当前进程的 host 级有效用户ID（映射后的 euid）。
///
/// User namespace 内的 euid 是命名空间相对的。该函数将当前进程的
/// namespace euid 通过 UserNamespace::map_uid_from_ns() 转换为 host UID。
/// 对于 root namespace 进程，map_uid_from_ns 返回 identity（input == output）。
///
/// 未映射的 UID 返回 None。65534 是有效的 host UID，不能用作授权哨兵。
pub fn current_host_euid() -> Option<u32> {
    let pid = current_pid()?;
    let table = PROCESS_TABLE.lock();
    let slot = table.get(pid)?;
    let proc = slot.as_ref()?.lock();

    let ns_euid = proc.credentials.try_read()?.euid;
    let user_ns = proc.user_ns.clone();
    // Drop locks before calling into user_ns to avoid holding PROCESS_TABLE
    // across the uid_map read lock.
    drop(proc);
    drop(table);

    user_ns.map_uid_from_ns(ns_euid)
}

/// R133-1 FIX: 判断当前进程是否为 host root（host-mapped euid == 0）。
///
/// Host-global privilege gates (audit, FIPS, trace, cgroup governance,
/// network device moves) MUST use this function instead of checking
/// `euid == 0`, which only proves namespace-level root.
#[inline]
pub fn current_is_host_root() -> bool {
    current_host_euid() == Some(0)
}

/// Single-lock snapshot of cgroup-governance authorization fields for the
/// current process. Replaces separate `current_credentials()`,
/// `current_has_cap_rights()`, `current_is_host_root()`, and
/// `get_audit_subject()` lock roundtrips while preserving exact lock ordering
/// (`PROCESS_TABLE -> PCB -> credentials/cap_table`, dropped before `user_ns`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CgroupGovernanceAuth {
    pub pid: ProcessId,
    pub ns_euid: u32,
    pub ns_egid: u32,
    pub host_euid: Option<u32>,
    pub is_host_root: bool,
    pub has_cap_rights: bool,
}

pub fn current_cgroup_governance_auth(rights: cap::CapRights) -> Option<CgroupGovernanceAuth> {
    current_cgroup_governance_auth_with_proc(rights, None)
}

pub fn current_cgroup_governance_auth_with_proc(
    rights: cap::CapRights,
    cached_proc: Option<&ProcessArc>,
) -> Option<CgroupGovernanceAuth> {
    let pid = current_pid()?;
    let (ns_euid, ns_egid, has_cap_rights, root_host_euid, non_root_user_ns) =
        if let Some(proc_arc) = cached_proc {
            let proc = proc_arc.lock();
            let creds = proc.credentials.try_read()?;
            let ns_euid = creds.euid;
            let ns_egid = creds.egid;
            drop(creds);
            let has_cap_rights = proc.cap_table.has_rights(rights);
            if proc.user_ns.is_root() {
                (ns_euid, ns_egid, has_cap_rights, Some(ns_euid), None)
            } else {
                (
                    ns_euid,
                    ns_egid,
                    has_cap_rights,
                    None,
                    Some(proc.user_ns.clone()),
                )
            }
        } else {
            let table = PROCESS_TABLE.read();
            let proc = table.get(pid)?.as_ref()?.lock();
            let creds = proc.credentials.try_read()?;
            let ns_euid = creds.euid;
            let ns_egid = creds.egid;
            drop(creds);
            let has_cap_rights = proc.cap_table.has_rights(rights);
            if proc.user_ns.is_root() {
                (ns_euid, ns_egid, has_cap_rights, Some(ns_euid), None)
            } else {
                (
                    ns_euid,
                    ns_egid,
                    has_cap_rights,
                    None,
                    Some(proc.user_ns.clone()),
                )
            }
        };
    let host_euid = match non_root_user_ns {
        Some(user_ns) => user_ns.map_uid_from_ns(ns_euid),
        None => root_host_euid,
    };
    let is_host_root = host_euid == Some(0);
    Some(CgroupGovernanceAuth {
        pid,
        ns_euid,
        ns_egid,
        host_euid,
        is_host_root,
        has_cap_rights,
    })
}

/// Fast cgroup read-governance check: returns `Some(true)` iff caller is host
/// root OR holds `rights`, avoiding `user_ns` `Arc::clone()` in the root
/// namespace and skipping `cap_table.has_rights()` scan when already host root.
pub fn current_has_cgroup_governance_with_proc(
    rights: cap::CapRights,
    cached_proc: Option<&ProcessArc>,
) -> Option<bool> {
    let pid = current_pid()?;
    let (ns_euid, fast_allowed, non_root_user_ns) = if let Some(proc_arc) = cached_proc {
        let proc = proc_arc.lock();
        let creds = proc.credentials.try_read()?;
        let ns_euid = creds.euid;
        drop(creds);
        if proc.user_ns.is_root() {
            let allowed = ns_euid == 0 || proc.cap_table.has_rights(rights);
            (ns_euid, allowed, None)
        } else if proc.cap_table.has_rights(rights) {
            (ns_euid, true, None)
        } else {
            (ns_euid, false, Some(proc.user_ns.clone()))
        }
    } else {
        let table = PROCESS_TABLE.read();
        let proc = table.get(pid)?.as_ref()?.lock();
        let creds = proc.credentials.try_read()?;
        let ns_euid = creds.euid;
        drop(creds);
        if proc.user_ns.is_root() {
            let allowed = ns_euid == 0 || proc.cap_table.has_rights(rights);
            (ns_euid, allowed, None)
        } else if proc.cap_table.has_rights(rights) {
            (ns_euid, true, None)
        } else {
            (ns_euid, false, Some(proc.user_ns.clone()))
        }
    };
    if fast_allowed {
        return Some(true);
    }
    Some(non_root_user_ns.and_then(|ns| ns.map_uid_from_ns(ns_euid)) == Some(0))
}

/// 获取当前进程的有效组ID
pub fn current_egid() -> Option<u32> {
    current_credentials().map(|c| c.egid)
}

/// R135-1 FIX: 获取当前进程的 host 级有效组ID（映射后的 egid）。
///
/// User namespace 内的 egid 是命名空间相对的。该函数将当前进程的
/// namespace egid 通过 UserNamespace::map_gid_from_ns() 转换为 host GID。
/// 对于 root namespace 进程，map_gid_from_ns 返回 identity（input == output）。
///
/// 如果 GID 未映射，返回 OVERFLOW_GID (65534) 以确保 fail-closed。
pub fn current_host_egid() -> Option<u32> {
    const OVERFLOW_GID: u32 = 65534;

    let pid = current_pid()?;
    let table = PROCESS_TABLE.lock();
    let slot = table.get(pid)?;
    let proc = slot.as_ref()?.lock();

    let ns_egid = proc.credentials.try_read()?.egid;
    let user_ns = proc.user_ns.clone();
    // Drop locks before calling into user_ns to avoid holding PROCESS_TABLE
    // across the gid_map read lock.
    drop(proc);
    drop(table);

    Some(user_ns.map_gid_from_ns(ns_egid).unwrap_or(OVERFLOW_GID))
}

/// F.1: 获取当前进程的挂载命名空间
///
/// Returns the current process's mount namespace, used by VFS for
/// namespace-aware path resolution.
pub fn current_mount_ns() -> Option<Arc<crate::mount_namespace::MountNamespace>> {
    let pid = current_pid()?;
    let table = PROCESS_TABLE.lock();
    let slot = table.get(pid)?;
    let proc = slot.as_ref()?.lock();
    Some(proc.mount_ns.clone())
}

/// F.1: 获取当前进程的IPC命名空间
///
/// Returns the current process's IPC namespace, used for isolating
/// System V IPC resources (message queues, semaphores, shared memory).
pub fn current_ipc_ns() -> Option<Arc<crate::ipc_namespace::IpcNamespace>> {
    let pid = current_pid()?;
    let table = PROCESS_TABLE.lock();
    let slot = table.get(pid)?;
    let proc = slot.as_ref()?.lock();
    Some(proc.ipc_ns.clone())
}

/// F.1: 获取当前进程的网络命名空间
///
/// Returns the current process's network namespace, used for isolating
/// network devices, sockets, and routing tables.
pub fn current_net_ns() -> Option<Arc<crate::net_namespace::NetNamespace>> {
    let pid = current_pid()?;
    let table = PROCESS_TABLE.lock();
    let slot = table.get(pid)?;
    let proc = slot.as_ref()?.lock();
    Some(proc.net_ns.clone())
}

/// R75-2 FIX: 获取当前进程的 IPC 命名空间 ID
///
/// Returns the current process's IPC namespace identifier, used for
/// partitioning IPC endpoint tables by namespace.
#[inline]
pub fn current_ipc_ns_id() -> Option<cap::NamespaceId> {
    current_ipc_ns().map(|ns| ns.id())
}

/// R75-1 FIX: 获取当前进程的网络命名空间 ID
///
/// Returns the current process's network namespace identifier, used for
/// partitioning socket tables and port bindings by namespace.
#[inline]
pub fn current_net_ns_id() -> Option<cap::NamespaceId> {
    current_net_ns().map(|ns| ns.id())
}

/// F.2: 获取当前进程的 Cgroup ID
///
/// Returns the current process's cgroup identifier, used for resource
/// accounting and limit enforcement by cgroup controllers.
#[inline]
pub fn current_cgroup_id() -> Option<crate::cgroup::CgroupId> {
    let pid = current_pid()?;
    let table = PROCESS_TABLE.lock();
    let slot = table.get(pid)?;
    let proc = slot.as_ref()?.lock();
    Some(proc.cgroup_id)
}

/// 获取当前进程的附属组列表
///
/// R39-3 FIX: 从共享凭证结构读取
/// 返回附属组ID的克隆列表，如果没有当前进程则返回 None
pub fn current_supplementary_groups() -> Result<Option<AdmittedVec<u32>>, CredentialsError> {
    let Some(pid) = current_pid() else {
        return Ok(None);
    };
    let Some(proc) = get_process(pid) else {
        return Ok(None);
    };
    let credentials = Arc::clone(&proc.lock().credentials);
    let creds = credentials
        .try_read()
        .ok_or(CredentialsError::PermissionDenied)?;
    AdmittedVec::try_copy_from_slice(HeapClass::CoreProcess, &creds.supplementary_groups)
        .map(Some)
        .map_err(|_| CredentialsError::OutOfMemory)
}

/// R135-1 FIX: 获取当前进程的 host 级附属组列表（映射后的 supplementary groups）。
///
/// 将当前进程的 namespace supplementary groups 通过
/// UserNamespace::map_gid_from_ns() 转换为 host GID 列表。
/// 对于 root namespace 进程，该映射为 identity（input == output）。
///
/// 未映射的 GID 将被替换为 OVERFLOW_GID (65534) 以确保 fail-closed。
pub fn current_host_supplementary_groups() -> Result<Option<AdmittedVec<u32>>, CredentialsError> {
    const OVERFLOW_GID: u32 = 65534;

    let Some((ns_groups, len, user_ns)) = snapshot_current_groups() else {
        return Ok(None);
    };
    let mut host_groups = AdmittedVec::new(HeapClass::CoreProcess);
    host_groups
        .try_reserve_exact(len)
        .map_err(|_| CredentialsError::OutOfMemory)?;
    for &group in &ns_groups[..len] {
        host_groups
            .push_reserved(user_ns.map_gid_from_ns(group).unwrap_or(OVERFLOW_GID))
            .map_err(|_| CredentialsError::OutOfMemory)?;
    }
    normalize_groups(&mut host_groups);
    Ok(Some(host_groups))
}

/// RF180-17/RF180-19: allocation-free host-group authorization predicate.
pub fn current_in_host_supplementary_group(host_gid: u32) -> Option<bool> {
    const OVERFLOW_GID: u32 = 65534;
    let (groups, len, user_ns) = snapshot_current_groups()?;
    Some(
        groups[..len]
            .iter()
            .any(|&group| user_ns.map_gid_from_ns(group).unwrap_or(OVERFLOW_GID) == host_gid),
    )
}

fn snapshot_current_groups() -> Option<(
    [u32; NGROUPS_MAX],
    usize,
    Arc<crate::user_namespace::UserNamespace>,
)> {
    let pid = current_pid()?;
    let process = get_process(pid)?;
    let proc = process.lock();
    let credentials = proc.credentials.try_read()?;
    let len = credentials.supplementary_groups.len().min(NGROUPS_MAX);
    let mut groups = [0u32; NGROUPS_MAX];
    groups[..len].copy_from_slice(&credentials.supplementary_groups[..len]);
    Some((groups, len, Arc::clone(&proc.user_ns)))
}

fn normalize_groups(groups: &mut AdmittedVec<u32>) {
    groups.sort_unstable();
    let mut previous = None;
    groups.retain(|group| {
        if previous == Some(*group) {
            false
        } else {
            previous = Some(*group);
            true
        }
    });
}

/// Maximum number of supplementary groups per process
///
/// This limit prevents memory exhaustion and keeps permission check performance reasonable.
/// Linux uses NGROUPS_MAX (typically 65536), but we use a smaller value for kernel simplicity.
pub const NGROUPS_MAX: usize = 256;

/// 设置当前进程的附属组列表
///
/// 会自动去重并排序，方便后续查找。
/// 最多保留 NGROUPS_MAX 个组以防止资源耗尽。
///
/// # Security
///
/// 只有 root 进程 (euid == 0) 可以修改附属组列表。
/// 非特权进程调用此函数将静默失败（返回 None）。
///
/// # Arguments
/// * `groups` - 新的附属组列表
///
/// # Returns
/// 成功返回 Some(())，没有当前进程或权限不足返回 None
pub fn set_current_supplementary_groups(groups: &[u32]) -> Result<(), CredentialsError> {
    if groups.len() > NGROUPS_MAX {
        return Err(CredentialsError::TooManyGroups);
    }
    let pid = current_pid().ok_or(CredentialsError::NoCurrentProcess)?;
    let process = get_process(pid).ok_or(CredentialsError::NoCurrentProcess)?;
    let credentials = {
        let proc = process.lock();
        Arc::clone(&proc.credentials)
    };
    let old = credentials.mutate(|creds| {
        if !creds.has_cap(CAP_SETGID) {
            return Err(CredentialsError::PermissionDenied);
        }

        // RF180-17 FIX: complete the admitted replacement before publication.
        let mut replacement = AdmittedVec::try_copy_from_slice(HeapClass::CoreProcess, groups)
            .map_err(|_| CredentialsError::OutOfMemory)?;
        normalize_groups(&mut replacement);
        if creds.supplementary_groups.as_slice() == replacement.as_slice() {
            return Ok(CredentialMutation::Unchanged(None));
        }
        Ok(CredentialMutation::Changed(Some(core::mem::replace(
            &mut creds.supplementary_groups,
            replacement,
        ))))
    })?;
    drop(old);
    Ok(())
}

/// 向当前进程添加一个附属组
///
/// 如果该组已存在则不会重复添加。
/// 如果已达到 NGROUPS_MAX 上限，添加操作被忽略。
///
/// # Security
///
/// 只有 root 进程 (euid == 0) 可以添加附属组。
/// 非特权进程调用此函数将静默失败（返回 None）。
///
/// # Arguments
/// * `gid` - 要添加的组ID
///
/// # Returns
/// 成功返回 Some(())，没有当前进程或权限不足返回 None
pub fn add_supplementary_group(gid: u32) -> Result<(), CredentialsError> {
    let pid = current_pid().ok_or(CredentialsError::NoCurrentProcess)?;
    let process = get_process(pid).ok_or(CredentialsError::NoCurrentProcess)?;
    let credentials = {
        let proc = process.lock();
        Arc::clone(&proc.credentials)
    };
    credentials.mutate(|creds| {
        if creds.euid != 0 {
            return Err(CredentialsError::PermissionDenied);
        }

        if creds.supplementary_groups.contains(&gid) {
            return Ok(CredentialMutation::Unchanged(()));
        }
        if creds.supplementary_groups.len() >= NGROUPS_MAX {
            return Err(CredentialsError::TooManyGroups);
        }
        creds
            .supplementary_groups
            .try_reserve(1)
            .map_err(|_| CredentialsError::OutOfMemory)?;
        creds
            .supplementary_groups
            .push_reserved(gid)
            .map_err(|_| CredentialsError::OutOfMemory)?;
        normalize_groups(&mut creds.supplementary_groups);
        Ok(CredentialMutation::Changed(()))
    })
}

/// 从当前进程移除一个附属组
///
/// 如果该组不存在则无操作
///
/// # Security
///
/// 只有 root 进程 (euid == 0) 可以移除附属组。
/// 非特权进程调用此函数将静默失败（返回 None）。
///
/// # Arguments
/// * `gid` - 要移除的组ID
///
/// # Returns
/// 成功返回 Some(())，没有当前进程或权限不足返回 None
pub fn remove_supplementary_group(gid: u32) -> Result<(), CredentialsError> {
    let pid = current_pid().ok_or(CredentialsError::NoCurrentProcess)?;
    let process = get_process(pid).ok_or(CredentialsError::NoCurrentProcess)?;
    let credentials = {
        let proc = process.lock();
        Arc::clone(&proc.credentials)
    };
    credentials.mutate(|creds| {
        if creds.euid != 0 {
            return Err(CredentialsError::PermissionDenied);
        }

        let old_len = creds.supplementary_groups.len();
        creds.supplementary_groups.retain(|&g| g != gid);
        if creds.supplementary_groups.len() != old_len {
            Ok(CredentialMutation::Changed(()))
        } else {
            Ok(CredentialMutation::Unchanged(()))
        }
    })
}

/// 获取当前进程的umask
pub fn current_umask() -> Option<u16> {
    let pid = current_pid()?;
    let table = PROCESS_TABLE.lock();
    let slot = table.get(pid)?;
    let proc = slot.as_ref()?.lock();
    Some(proc.fs.umask())
}

/// 设置当前进程的umask，返回旧的umask
pub fn set_current_umask(new_mask: u16) -> Option<u16> {
    let pid = current_pid()?;
    with_process_ref(pid, |proc_arc| {
        let mut proc = proc_arc.lock();
        proc.fs.set_umask(new_mask & 0o777) // 只保留权限位
    })
}

// ========== 能力表访问 ==========

/// Test the current process's aggregate capability rights without exposing its
/// mutable capability table to callers.
///
/// RF186-12: raw `CapTable` access made unmediated mint/revoke APIs reachable
/// outside kernel-core. Keep production tables private and export only the
/// narrow authorization query required by policy gates. Missing current-process
/// state fails closed.
pub fn current_has_cap_rights(rights: cap::CapRights) -> bool {
    let Some(pid) = current_pid() else {
        return false;
    };
    let table = PROCESS_TABLE.lock();
    let Some(Some(process)) = table.get(pid) else {
        return false;
    };
    let authorized = process.lock().cap_table.has_rights(rights);
    authorized
}

// ========== Seccomp/Pledge 沙箱访问 ==========

use seccomp::SeccompVerdict;

/// 评估当前进程的 seccomp 过滤器
///
/// 在系统调用分发前调用此函数检查 seccomp 过滤器和 pledge 限制。
///
/// # Arguments
/// * `syscall_nr` - 系统调用号
/// * `args` - 系统调用参数数组 (6 个参数)
///
/// # Returns
/// 返回 seccomp 评估结果:
/// - `SeccompAction::Allow` - 允许执行
/// - `SeccompAction::Kill` - 终止进程
/// - `SeccompAction::Errno(e)` - 返回错误码
/// - `SeccompAction::Trap` - 触发 SIGSYS
/// - `SeccompAction::Log` - 记录日志但允许执行
/// Issue #109 §4.1: Global monotonic fast-path flag set (`Ordering::Release`)
/// whenever any process installs a seccomp filter or pledge state.
///
/// Paired with per-process `Process::has_seccomp_or_pledge` (`Release`/`Acquire`).
/// Rules are always committed into `seccomp_state` / `pledge_state` under the
/// PCB lock BEFORE publishing this flag so readers observing `false` with
/// `Acquire` are guaranteed that no seccomp/pledge filter exists.
static ANY_SECCOMP_OR_PLEDGE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Per-task Spectre speculation control bits stored in [`Process::spec_ctrl_flags`].
pub const SPEC_FLAG_SSBD: u8 = 1 << 0;
pub const SPEC_FLAG_SSBD_FORCE: u8 = 1 << 1;
pub const SPEC_FLAG_IB: u8 = 1 << 2;
pub const SPEC_FLAG_IB_FORCE: u8 = 1 << 3;

/// Capability/policy bitmask returned by [`query_spec_ctrl_caps`] (matches
/// `security::spectre::SPEC_CAP_*`).
pub const SPEC_CAP_POLICY_ENABLED: u8 = 1 << 0;
pub const SPEC_CAP_SSBD_SUPPORTED: u8 = 1 << 1;
pub const SPEC_CAP_SSB_NO: u8 = 1 << 2;
pub const SPEC_CAP_SSBD_GLOBAL: u8 = 1 << 3;
pub const SPEC_CAP_STIBP_SUPPORTED: u8 = 1 << 4;
pub const SPEC_CAP_IBPB_SUPPORTED: u8 = 1 << 5;
pub const SPEC_CAP_IB_GLOBAL: u8 = 1 << 6;

/// Full zero-lock security-domain identity used by the scheduler to decide
/// conditional Spectre v2 IBPB on cross-domain context switches.
///
/// Captures `user_ns` identity (`Arc::as_ptr`) alongside all real/effective/saved
/// UIDs/GIDs and permitted/effective POSIX capability masks so a container root
/// (`euid=0` in a child `UserNamespace`) or a less-privileged process switching
/// to a capability-bearing or setuid process NEVER elides IBPB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecurityDomainKey {
    pub user_ns_ptr: usize,
    pub uid: u32,
    pub euid: u32,
    pub suid: u32,
    pub gid: u32,
    pub egid: u32,
    pub sgid: u32,
    pub cap_permitted: u64,
    pub cap_effective: u64,
}

static SPEC_CTRL_SYNC_HOOK: Once<fn(bool, bool)> = Once::new();
static SPEC_CTRL_CAPS_HOOK: Once<fn() -> u8> = Once::new();

/// Register `security::spectre` per-task `IA32_SPEC_CTRL` sync and capability hooks
/// without introducing a crate cycle between `kernel_core` and `security`.
pub fn register_spec_ctrl_hooks(sync: fn(bool, bool), caps: fn() -> u8) {
    let _ = SPEC_CTRL_SYNC_HOOK.call_once(|| sync);
    let _ = SPEC_CTRL_CAPS_HOOK.call_once(|| caps);
}

/// Immediately synchronize the current CPU's `IA32_SPEC_CTRL` MSR with the
/// calling task's `SPEC_FLAG_SSBD` / `SPEC_FLAG_IB` bits.
#[inline]
pub fn apply_current_task_spec_ctrl(flags: u8) {
    if let Some(hook) = SPEC_CTRL_SYNC_HOOK.get().copied() {
        hook((flags & SPEC_FLAG_SSBD) != 0, (flags & SPEC_FLAG_IB) != 0);
    }
}

/// Query hardware/policy speculation-control capability bitmask (`SPEC_CAP_*`).
#[inline]
pub fn query_spec_ctrl_caps() -> u8 {
    SPEC_CTRL_CAPS_HOOK.get().copied().map_or(0, |hook| hook())
}

impl Process {
    /// Non-blocking snapshot of this task's full security domain (`user_ns` +
    /// real/effective/saved UID/GID + permitted/effective capabilities) for
    /// scheduler cross-domain IBPB checks (`None` on write contention -> fail closed).
    #[inline]
    pub fn try_security_domain(&self) -> Option<SecurityDomainKey> {
        let c = self.credentials.try_read()?;
        Some(SecurityDomainKey {
            user_ns_ptr: Arc::as_ptr(&self.user_ns) as usize,
            uid: c.uid,
            euid: c.euid,
            suid: c.suid,
            gid: c.gid,
            egid: c.egid,
            sgid: c.sgid,
            cap_permitted: c.cap_permitted,
            cap_effective: c.cap_effective,
        })
    }

    /// Publish the current `seccomp_state` / `pledge_state` activity into the
    /// fail-closed atomic fast-path flags.
    ///
    /// Must be called by every writer after mutating `seccomp_state` or
    /// `pledge_state` (before releasing the PCB lock or exposing a new child).
    /// Also arms sticky per-task Spectre v2/v4 (`SPEC_FLAG_SSBD` + `SPEC_FLAG_IB`)
    /// mitigations when any seccomp/pledge sandbox is active (matching Linux's
    /// `arch_seccomp_spec_mitigate()`).
    #[inline]
    pub fn sync_seccomp_or_pledge_flag(&self) {
        let active = self.seccomp_state.has_filters() || self.pledge_state.is_some();
        if active {
            ANY_SECCOMP_OR_PLEDGE_ACTIVE.store(true, Ordering::Release);
            let new_flags = self.spec_ctrl_flags.fetch_or(
                SPEC_FLAG_SSBD | SPEC_FLAG_SSBD_FORCE | SPEC_FLAG_IB | SPEC_FLAG_IB_FORCE,
                Ordering::Release,
            ) | SPEC_FLAG_SSBD
                | SPEC_FLAG_SSBD_FORCE
                | SPEC_FLAG_IB
                | SPEC_FLAG_IB_FORCE;
            if current_pid() == Some(self.pid) {
                apply_current_task_spec_ctrl(new_flags);
            }
        }
        self.has_seccomp_or_pledge.store(active, Ordering::Release);
        bump_syscall_slow_event_seq();
    }
}

/// Evaluate seccomp/pledge filters for an already-locked `Process`, gated by
/// the fail-closed `Acquire`/`Release` atomic fast-path flags.
#[inline]
pub(crate) fn evaluate_seccomp_locked(
    proc: &Process,
    syscall_nr: u64,
    args: &[u64; 6],
) -> SeccompVerdict {
    if !ANY_SECCOMP_OR_PLEDGE_ACTIVE.load(Ordering::Acquire)
        || !proc.has_seccomp_or_pledge.load(Ordering::Acquire)
    {
        return SeccompVerdict::allow();
    }

    // First check pledge if set
    if let Some(ref pledge) = proc.pledge_state {
        if !pledge.allows(syscall_nr, args) {
            return SeccompVerdict::kill(0);
        }
    }

    // Then evaluate seccomp filters
    if proc.seccomp_state.has_filters() {
        let mut verdict = proc.seccomp_state.evaluate(syscall_nr, args);

        // R25-5 FIX: Honor log_violations flag
        // When log_violations is set, convert Allow to Log for auditing
        if proc.seccomp_state.log_violations {
            if matches!(verdict.action, seccomp::SeccompAction::Allow) {
                verdict.action = seccomp::SeccompAction::Log;
            }
        }

        verdict
    } else {
        SeccompVerdict::allow()
    }
}

pub fn evaluate_seccomp(syscall_nr: u64, args: &[u64; 6]) -> SeccompVerdict {
    let pid = match current_pid() {
        Some(p) => p,
        None => return SeccompVerdict::kill(0),
    };

    // R148-I1 FIX: Use get_process() instead of holding PROCESS_TABLE lock
    // for the entire seccomp evaluation.  get_process() briefly locks the
    // table to clone the Arc, then releases.  Only the per-process Mutex is
    // held during the O(n) filter evaluation, removing PROCESS_TABLE as a
    // global contention point on every syscall.
    let proc_arc = match get_process(pid) {
        Some(p) => p,
        None => return SeccompVerdict::kill(0),
    };
    let proc = proc_arc.lock();
    evaluate_seccomp_locked(&proc, syscall_nr, args)
}

/// 检查当前进程是否启用了 seccomp
pub fn has_seccomp_enabled() -> bool {
    if !ANY_SECCOMP_OR_PLEDGE_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let pid = match current_pid() {
        Some(p) => p,
        None => return false,
    };

    let Some(proc_arc) = get_process(pid) else {
        return false;
    };
    let proc = proc_arc.lock();
    proc.has_seccomp_or_pledge.load(Ordering::Acquire)
}

/// 检查当前进程是否设置了 no_new_privs
pub fn has_no_new_privs() -> bool {
    let pid = match current_pid() {
        Some(p) => p,
        None => return false,
    };

    let table = PROCESS_TABLE.lock();
    let slot = match table.get(pid) {
        Some(s) => s,
        None => return false,
    };
    let proc = match slot.as_ref() {
        Some(p) => p.lock(),
        None => return false,
    };

    proc.seccomp_state.no_new_privs
}

/// H.3 KPTI: Look up the user PML4 physical address for a given kernel memory_space.
///
/// Scans the process table for a process whose `memory_space` matches the given
/// kernel CR3, returning its `user_memory_space` (0 if KPTI is not active for that
/// process, or if no match is found).
///
/// R118-6 FIX: This function is now only used by `sync_kpti_cr3()` as a recovery
/// path when the caller updates `user_memory_space` in the PCB without changing CR3.
/// The scheduler hot path passes `user_memory_space` directly to
/// `activate_memory_space()`, avoiding the O(n) scan + Mutex acquisition.
///
/// # Performance
///
/// Linear scan of the process table — intentionally kept out of the scheduler hot path.
fn lookup_user_memory_space(kernel_memory_space: usize) -> usize {
    let table = PROCESS_TABLE.lock();
    for slot in table.iter() {
        if let Some(arc) = slot {
            let proc = arc.lock();
            if proc.memory_space == kernel_memory_space {
                return proc.user_memory_space;
            }
        }
    }
    0
}

/// 激活指定的地址空间
///
/// 切换到进程的页表。memory_space 为 0 时使用引导时的页表（内核共享页表）。
/// 调用 Cr3::write 会刷新 TLB，确保新地址空间立即生效。
///
/// # R118-6 FIX: Direct user_memory_space parameter
///
/// The optional `user_memory_space` parameter eliminates the need for
/// `lookup_user_memory_space()` in the scheduler hot path.  Callers that know
/// the user PML4 (context switch, sys_exec) pass it directly; callers that
/// don't care (boot CR3, test code) pass `None`.
///
/// # Arguments
/// * `memory_space` - 进程的 PML4 物理地址，0 表示使用引导页表
/// * `user_memory_space` - H.3 KPTI user PML4 physical address.
///   `Some(phys)` installs a dual KPTI context; `None` skips KPTI update
///   unless CR3 actually changes (in which case single-root is installed).
///
/// # Safety
/// 这个函数会修改 CR3 寄存器，调用者必须确保：
/// - memory_space 指向有效的 PML4 页表
/// - 内核代码和数据在新旧页表中都有正确映射
pub fn activate_memory_space(memory_space: usize, user_memory_space: Option<usize>) {
    activate_memory_space_exclusive(memory_space, user_memory_space, false);
}

/// Activate `memory_space` / `user_memory_space` and atomically publish whether
/// the incoming task is the sole owner of its user address space
/// (`single_mm == true` iff `memory_space != 0 && Arc::strong_count(&proc.mm) == 1`).
pub fn activate_memory_space_exclusive(
    memory_space: usize,
    user_memory_space: Option<usize>,
    single_mm: bool,
) {
    let single_mm = single_mm && memory_space != 0;
    let (boot_frame, boot_flags) = *BOOT_CR3;
    let kpti_pcid = mm::tlb_shootdown::kpti_pcid_active();
    let (current_frame, current_raw) = Cr3::read_raw();
    let current_pcid = (current_raw & 0x0FFF) as u16;

    let (target_frame, target_flags) = if memory_space == 0 {
        // 使用引导页表（内核进程或尚未分配独立页表的进程）
        (boot_frame, boot_flags)
    } else {
        // 使用进程的独立页表
        (
            PhysFrame::containing_address(PhysAddr::new(memory_space as u64)),
            boot_flags, // 使用相同的 CR3 标志
        )
    };

    let target_cr3_phys = target_frame.start_address().as_u64();
    let user_cr3 = user_memory_space.unwrap_or(0);
    let use_kpti_pcid = kpti_pcid && user_cr3 != 0 && (user_cr3 as u64) != target_cr3_phys;
    let desired_pcid = if use_kpti_pcid {
        mm::tlb_shootdown::KPTI_PCID_KERNEL
    } else {
        0
    };
    let need_cr3_switch =
        target_frame != current_frame || (kpti_pcid && current_pcid != desired_pcid);
    // Update KPTI state when: (a) CR3/PCID is changing, or (b) caller explicitly
    // provides a user_memory_space (e.g., sys_exec re-sync after Phase 4).
    let should_update_kpti = need_cr3_switch || user_memory_space.is_some();

    // R118-6 safety net: When KPTI is globally enabled, context-switching to a
    // user address space (memory_space != 0) without an explicit user_memory_space
    // is likely a caller bug. Debug-assert to catch missed call sites early.
    #[cfg(debug_assertions)]
    if memory_space != 0 && user_memory_space.is_none() && security::is_kpti_enabled() {
        klog!(Warn,
            "activate_memory_space: KPTI enabled but user_memory_space=None for cr3=0x{:x} — KPTI will be single-root for this switch",
            memory_space
        );
    }

    // Issue #109 §1.2 (H2): publish and serialize whenever CR3 changes OR this
    // CPU's tracked slot has not yet been initialized to `target_cr3_phys`.
    // Keep the CR3 switch and KPTI per-CPU metadata update inside one
    // interrupt-disabled section so no Ring-0 IRQ/fault can observe a torn pair.
    let need_track_publish = mm::tlb_shootdown::current_cpu_cr3() != target_cr3_phys;
    if need_cr3_switch || need_track_publish || should_update_kpti {
        x86_64::instructions::interrupts::without_interrupts(|| {
            let (cur_frame, cur_raw) = Cr3::read_raw();
            let cur_pcid = (cur_raw & 0x0FFF) as u16;
            let need_switch_or_track = cur_frame != target_frame
                || (kpti_pcid && cur_pcid != desired_pcid)
                || mm::tlb_shootdown::current_cpu_cr3() != target_cr3_phys;
            if need_switch_or_track {
                mm::tlb_shootdown::track_cr3_switch(target_cr3_phys);
                if use_kpti_pcid {
                    // Fixed 2-PCID KPTI: flush both kernel PCID (NOFLUSH=0) and
                    // user PCID (INVPCID type 1) on every address-space switch so
                    // no stale translations from any prior AS survive on this CPU.
                    unsafe {
                        mm::tlb_shootdown::write_cr3_pcid(
                            target_cr3_phys,
                            mm::tlb_shootdown::KPTI_PCID_KERNEL,
                            false,
                        );
                        mm::tlb_shootdown::invpcid_single_context(
                            mm::tlb_shootdown::KPTI_PCID_USER,
                        );
                    }
                } else if kpti_pcid {
                    unsafe {
                        mm::tlb_shootdown::write_cr3_pcid(target_cr3_phys, 0, false);
                        mm::tlb_shootdown::invpcid_all_nonglobal();
                    }
                } else {
                    unsafe { Cr3::write(target_frame, target_flags) };
                }
            }

            if should_update_kpti {
                if !need_switch_or_track && use_kpti_pcid {
                    let prev_user = security::kaslr::current_kpti_context().user_cr3 & !0x0FFF;
                    if prev_user != ((user_cr3 as u64) & !0x0FFF) {
                        unsafe {
                            mm::tlb_shootdown::invpcid_single_context(
                                mm::tlb_shootdown::KPTI_PCID_USER,
                            );
                        }
                    }
                }
                let kpti_ctx = if user_cr3 != 0 {
                    security::KptiContext::dual(user_cr3 as u64, target_cr3_phys, desired_pcid)
                } else {
                    security::KptiContext::single(target_cr3_phys)
                };

                security::install_kpti_context(kpti_ctx);

                // H.3 KPTI: Also update the per-CPU GS-addressable CR3 pair used
                // by the syscall entry/exit assembly trampoline. When fixed 2-PCID
                // KPTI is active, encode (USER_PCID|NOFLUSH, KERNEL_PCID|NOFLUSH)
                // so Ring-3 <-> Ring-0 transitions never flush the TLB.
                if use_kpti_pcid {
                    let user_cr3_val = mm::tlb_shootdown::encode_cr3_pcid(
                        user_cr3 as u64,
                        mm::tlb_shootdown::KPTI_PCID_USER,
                        true,
                    );
                    let kernel_cr3_val = mm::tlb_shootdown::encode_cr3_pcid(
                        target_cr3_phys,
                        mm::tlb_shootdown::KPTI_PCID_KERNEL,
                        true,
                    );
                    notify_kpti_cr3_update(user_cr3_val, kernel_cr3_val);
                } else {
                    let user_cr3_val = if user_cr3 != 0 {
                        user_cr3 as u64
                    } else {
                        target_cr3_phys
                    };
                    notify_kpti_cr3_update(user_cr3_val, target_cr3_phys);
                }
            }
            mm::tlb_shootdown::set_current_cpu_single_mm(single_mm);
        });
    } else {
        mm::tlb_shootdown::set_current_cpu_single_mm(single_mm);
    }
}

/// Park this CPU on `BOOT_CR3` during a blocked wait (lazy-TLB), removing it
/// from targeted TLB shootdowns while the current task is halted in Ring 0.
///
/// Memory ordering when **leaving** a user address space (`IF=0`):
/// 1. Check `Cr3::read().0 != boot_frame` (returns `false` if already on
///    `BOOT_CR3`, e.g. kernel thread or outer lazy-TLB guard).
/// 2. Write `Cr3::write(boot_frame, boot_flags)` FIRST so hardware leaves the
///    user root and flushes all non-global user TLB entries before unpublishing
///    the user CR3 from `CPU_ACTIVE_CR3`.
/// 3. Publish `BOOT_CR3` via `track_cr3_switch` (`SeqCst`) so subsequent remote
///    shootdowns on the user address space skip this CPU.
/// 4. Synchronize both `PER_CPU_DATA` and GS-relative `SyscallPerCpu` KPTI
///    metadata to `single(BOOT_CR3)` so paranoid IDT stubs (`#NMI`/`#DF`) match
///    hardware CR3.
/// 5. Drain any shootdown already queued before step 3 (`handle_shootdown_ipi`)
///    so waiting senders observe their ACK immediately.
#[cfg(target_os = "none")]
pub fn enter_lazy_kernel_cr3() -> bool {
    let (boot_frame, boot_flags) = *BOOT_CR3;
    let boot_cr3_phys = boot_frame.start_address().as_u64();
    if boot_cr3_phys == 0 {
        return false;
    }

    x86_64::instructions::interrupts::without_interrupts(|| {
        let kpti_pcid = mm::tlb_shootdown::kpti_pcid_active();
        let (current_frame, current_raw) = Cr3::read_raw();
        if current_frame == boot_frame && (!kpti_pcid || (current_raw & 0x0FFF) == 0) {
            return false;
        }
        if kpti_pcid {
            // Flush all PCIDs (0, KPTI_KERNEL_PCID, KPTI_USER_PCID) strictly
            // BEFORE unpublishing the user root from CPU_ACTIVE_CR3.
            unsafe {
                mm::tlb_shootdown::write_cr3_pcid(boot_cr3_phys, 0, false);
                mm::tlb_shootdown::invpcid_all_nonglobal();
            }
        } else {
            unsafe { Cr3::write(boot_frame, boot_flags) };
        }
        mm::tlb_shootdown::track_cr3_switch(boot_cr3_phys);

        let kpti_ctx = security::KptiContext::single(boot_cr3_phys);
        security::install_kpti_context(kpti_ctx);
        notify_kpti_cr3_update(boot_cr3_phys, boot_cr3_phys);

        mm::tlb_shootdown::handle_shootdown_ipi();
        true
    })
}

#[cfg(not(target_os = "none"))]
#[inline]
pub fn enter_lazy_kernel_cr3() -> bool {
    false
}

/// Restore `pid`'s user address space `(memory_space, user_memory_space)` after
/// leaving a blocked wait, if this CPU is still parked on `BOOT_CR3`.
///
/// If a context switch already switched away and later resumed `pid` via
/// `execute_switch`, hardware CR3 is no longer `BOOT_CR3` and this returns
/// immediately without locking the PCB or rewriting CR3.
#[cfg(target_os = "none")]
pub fn leave_lazy_kernel_cr3(pid: ProcessId) {
    let (boot_frame, _) = *BOOT_CR3;
    if Cr3::read().0 != boot_frame {
        return;
    }
    if current_pid() != Some(pid) {
        return;
    }
    let Some(proc_arc) = get_process(pid) else {
        return;
    };
    let (memory_space, user_memory_space, single_mm) = {
        let proc = proc_arc.lock();
        if proc.state == ProcessState::Zombie || proc.memory_space == 0 {
            return;
        }
        (
            proc.memory_space,
            proc.user_memory_space,
            Arc::strong_count(&proc.mm) == 1,
        )
    };
    // Re-entering a user address space publishes `memory_space` to
    // `CPU_ACTIVE_CR3` (`SeqCst`) BEFORE writing CR3, serializing against any
    // concurrent remote shootdown and restoring dual KPTI metadata under IF=0.
    activate_memory_space_exclusive(memory_space, Some(user_memory_space), single_mm);
}

#[cfg(not(target_os = "none"))]
#[inline]
pub fn leave_lazy_kernel_cr3(_pid: ProcessId) {}

/// H.3 KPTI: Re-synchronize per-CPU KPTI CR3 pair for the currently loaded address space.
///
/// This must be called after `user_memory_space` is updated in the PCB but CR3 has
/// not changed (e.g., after `sys_execve` commits the new user PML4 into the PCB —
/// `activate_memory_space` already ran before the user PML4 existed, so the per-CPU
/// state was installed as "single" context).
///
/// The function re-reads the current CR3, looks up the corresponding `user_memory_space`,
/// and pushes the (user_cr3, kernel_cr3) pair to the per-CPU GS-addressable fields
/// used by the syscall assembly trampoline.
pub fn sync_kpti_cr3() {
    // R118-7 FIX: CR3 read moved inside without_interrupts to prevent TOCTOU.
    //
    // Previously, Cr3::read() was outside the interrupt-disabled section.
    // A timer IRQ between the read and the lookup could trigger a context switch,
    // changing CR3 to a different process's page table. The lookup would then
    // find the wrong (or no) user_memory_space, installing a stale KPTI context.
    x86_64::instructions::interrupts::without_interrupts(|| {
        let kpti_pcid = mm::tlb_shootdown::kpti_pcid_active();
        let (current_frame, _) = Cr3::read();
        let current_cr3_phys = current_frame.start_address().as_u64();
        let memory_space = current_cr3_phys as usize;
        let user_cr3 = if memory_space != 0 {
            lookup_user_memory_space(memory_space)
        } else {
            0
        };

        let use_kpti_pcid = kpti_pcid && user_cr3 != 0 && (user_cr3 as u64) != current_cr3_phys;
        if use_kpti_pcid {
            unsafe {
                mm::tlb_shootdown::write_cr3_pcid(
                    current_cr3_phys,
                    mm::tlb_shootdown::KPTI_PCID_KERNEL,
                    false,
                );
                mm::tlb_shootdown::invpcid_single_context(mm::tlb_shootdown::KPTI_PCID_USER);
            }
            let kpti_ctx = security::KptiContext::dual(
                user_cr3 as u64,
                current_cr3_phys,
                mm::tlb_shootdown::KPTI_PCID_KERNEL,
            );
            security::install_kpti_context(kpti_ctx);
            let user_cr3_val = mm::tlb_shootdown::encode_cr3_pcid(
                user_cr3 as u64,
                mm::tlb_shootdown::KPTI_PCID_USER,
                true,
            );
            let kernel_cr3_val = mm::tlb_shootdown::encode_cr3_pcid(
                current_cr3_phys,
                mm::tlb_shootdown::KPTI_PCID_KERNEL,
                true,
            );
            notify_kpti_cr3_update(user_cr3_val, kernel_cr3_val);
        } else {
            let kpti_ctx = if user_cr3 != 0 {
                security::KptiContext::dual(user_cr3 as u64, current_cr3_phys, 0)
            } else {
                security::KptiContext::single(current_cr3_phys)
            };

            security::install_kpti_context(kpti_ctx);

            let user_cr3_val = if user_cr3 != 0 {
                user_cr3 as u64
            } else {
                current_cr3_phys
            };
            notify_kpti_cr3_update(user_cr3_val, current_cr3_phys);
        }
    });
}

/// 获取进程
///
/// # Arguments
/// * `pid` - 进程 ID
///
/// # Returns
/// 如果进程存在，返回进程的 Arc 引用；否则返回 None
pub fn get_process(pid: ProcessId) -> Option<ProcessArc> {
    let table = PROCESS_TABLE.read();
    table.get(pid).and_then(|slot| slot.clone())
}

/// Borrow `&ProcessArc` directly under `PROCESS_TABLE.read()` without atomic
/// `Arc::clone` / `Arc::drop`. Callers MUST respect the documented lock order
/// (`PROCESS_TABLE -> Process`) and must never re-acquire `PROCESS_TABLE` inside `f`.
#[inline]
pub fn with_process_ref<R>(pid: ProcessId, f: impl FnOnce(&ProcessArc) -> R) -> Option<R> {
    let table = PROCESS_TABLE.read();
    let proc_ref = table.get(pid)?.as_ref()?;
    Some(f(proc_ref))
}

/// R171-G5-1 FIX: non-blocking `PROCESS_TABLE` lookup for IRQ / timer-tick context.
///
/// Mirrors [`get_process`] but acquires `PROCESS_TABLE` with `try_lock`, so a
/// caller running in IRQ context (the socket-timeout tick scan in
/// `SocketWaiters::check_timeouts`, the timed-wait timer scan in
/// `wq_timeout_wake_by_seq`) never blocks on the table lock — closing the same
/// self-deadlock class as R169-2 / R170-1 (a writer holding `PROCESS_TABLE`
/// while the timer IRQ fires on the same CPU and re-enters the table).
///
/// Tri-state result (the contended case is DISTINCT from "process gone"):
/// - `None`            — the table was contended; the caller MUST defer (retry on
///                       a later tick) and MUST NOT treat this as "process gone".
/// - `Some(None)`      — the lock was taken and there is no live PCB for `pid`.
/// - `Some(Some(arc))` — the lock was taken and the live PCB was cloned out.
///
/// Only clones an `Arc` under the (briefly held) lock — no allocation — so it is
/// safe on the IRQ tick path.
pub fn try_get_process(pid: ProcessId) -> Option<Option<ProcessArc>> {
    let table = PROCESS_TABLE.try_read()?;
    Some(table.get(pid).and_then(|slot| slot.clone()))
}

/// Non-blocking `PROCESS_TABLE.try_read()` lookup that borrows `&ProcessArc`
/// directly without cloning/dropping the `Arc` (eliminating global refcount
/// atomic bounces on every `#PF` demand fault).
///
/// Returns `None` if `PROCESS_TABLE` is write-contended, `Some(None)` if `pid`
/// is absent, or `Some(Some(result))` after invoking `f`.
#[inline]
pub fn try_with_process_ref<R>(
    pid: ProcessId,
    f: impl FnOnce(&ProcessArc) -> R,
) -> Option<Option<R>> {
    let table = PROCESS_TABLE.try_read()?;
    Some(table.get(pid).and_then(|slot| slot.as_ref()).map(f))
}

/// R171-G5-1 runtime probe: verify `try_get_process` never blocks when
/// `PROCESS_TABLE` is held (as on a timer IRQ interrupting a table writer on
/// the same CPU) and distinguishes contended (`None`) from absent (`Some(None)`).
pub fn run_non_blocking_get_process_irq_self_test() -> Result<(), &'static str> {
    x86_64::instructions::interrupts::without_interrupts(|| {
        // 1. Contended path: hold PROCESS_TABLE on this CPU and call
        //    try_get_process without releasing the lock. A blocking lookup
        //    would self-deadlock immediately; try_get_process must return None.
        {
            let _held = PROCESS_TABLE.lock();
            if try_get_process(0).is_some() {
                return Err(
                    "try_get_process(0) did not return None while PROCESS_TABLE was locked",
                );
            }
            if try_get_process(1).is_some() {
                return Err(
                    "try_get_process(1) did not return None while PROCESS_TABLE was locked",
                );
            }
            if try_get_process(usize::MAX).is_some() {
                return Err(
                    "try_get_process(usize::MAX) did not distinguish contended lock from absent PID",
                );
            }
        }

        // 2. Uncontended path: after releasing PROCESS_TABLE, an absent PID
        //    must return Some(None) and any live current_pid must return Some(Some(_)).
        match try_get_process(usize::MAX) {
            Some(None) => {}
            None => return Err("try_get_process(usize::MAX) reported contended after unlock"),
            Some(Some(_)) => return Err("try_get_process(usize::MAX) returned a live PCB"),
        }
        if let Some(pid) = current_pid() {
            match try_get_process(pid) {
                Some(Some(_)) => {}
                Some(None) => return Err("try_get_process(current_pid) missed live process"),
                None => return Err("try_get_process(current_pid) contended unexpectedly"),
            }
        }
        Ok(())
    })
}

/// 注册调度器的清理回调，用于在 PCB 删除时同步调度器状态
pub fn register_cleanup_notifier(callback: SchedulerCleanupCallback) {
    let _ = SCHEDULER_CLEANUP.call_once(|| callback);
}

/// 注册IPC清理回调，用于在进程退出时清理其端点
pub fn register_ipc_cleanup(callback: IpcCleanupCallback) {
    let _ = IPC_CLEANUP.call_once(|| callback);
}

/// Register the exit-time robust-futex list walker supplied by the IPC crate.
/// Registration is separate from the post-reap IPC cleanup callback because a
/// robust list must be walked while the dying task's address space is still
/// mapped (before `cleanup_zombie()` can free it).
pub fn register_robust_futex_cleanup(callback: RobustFutexCleanupCallback) {
    let _ = ROBUST_FUTEX_CLEANUP.call_once(|| callback);
}

/// Register the scheduler's prepare/commit/cancel admission transaction.
pub fn register_scheduler_admission(
    reserve: SchedulerReserveCallback,
    commit: SchedulerCommitCallback,
    cancel: SchedulerCancelCallback,
) {
    let _ = SCHEDULER_ADMISSION.call_once(|| SchedulerAdmissionCallbacks {
        reserve,
        commit,
        cancel,
    });
}

/// 注册 futex 唤醒回调，用于线程退出时唤醒等待者
pub fn register_futex_wake(callback: FutexWakeCallback) {
    let _ = FUTEX_WAKE.call_once(|| callback);
}

/// Register the futex key-space drop that exec runs (GAP-5 review F7).
pub fn register_futex_exec(callback: FutexExecCallback) {
    let _ = FUTEX_EXEC.call_once(|| callback);
}

/// GAP-5 futex parity (review F7): the `mm` object, and so its futex key
/// space, survives exec. Buckets keyed by the old image's addresses, PI owner
/// state included, must not meet the new image's waiters. Call with no PCB or
/// futex lock held.
pub(crate) fn notify_futex_exec(space: usize) {
    if let Some(cb) = FUTEX_EXEC.get().copied() {
        let _ = cb(space);
    }
}

/// 通知调度器进程已被移除
///
/// RF178-33 / P1-B: generation is load-bearing. Call only with the reaped
/// task's identity captured under the PCB lock before the slot was cleared.
fn notify_scheduler_process_removed(pid: ProcessId, generation: u64) {
    if let Some(cb) = SCHEDULER_CLEANUP.get().copied() {
        cb(pid, generation);
    }
}

/// 通知IPC子系统清理进程端点
/// R37-2 FIX (Codex review): Pass TGID to avoid re-locking the process in callback.
/// R75-2 FIX: Pass IPC namespace ID for per-namespace endpoint cleanup.
/// R180-5 FIX: Pass reaped generation so delayed cleanup cannot target a recycled PID.
fn notify_ipc_process_cleanup(
    pid: ProcessId,
    tgid: ProcessId,
    ipc_ns_id: cap::NamespaceId,
    generation: u64,
) {
    if let Some(cb) = IPC_CLEANUP.get().copied() {
        cb(pid, tgid, ipc_ns_id, generation);
    }
}

/// Invoke the robust-futex walker after a task publishes `Zombie`. No PCB lock
/// is held here; the callback may snapshot user-memory metadata and temporarily
/// switch to the target address space. A missing callback is a safe no-op during
/// early boot, before the IPC subsystem has registered its implementation.
fn notify_robust_futex_cleanup(
    pid: ProcessId,
    tgid: ProcessId,
    generation: u64,
    owner_tid: ProcessId,
) {
    if let Some(cb) = ROBUST_FUTEX_CLEANUP.get().copied() {
        cb(pid, tgid, generation, owner_tid);
    }
}

/// Fallibly reserve an exact scheduler queue entry before a process-creation
/// transaction reaches an irreversible commit point.
pub fn prepare_scheduler_add_process(
    process: ProcessArc,
) -> Result<SchedulerAddPermit, SchedulerAddError> {
    let callbacks = SCHEDULER_ADMISSION
        .get()
        .copied()
        .ok_or(SchedulerAddError::Unavailable)?;
    prepare_scheduler_add_process_with(process, callbacks)
}

fn prepare_scheduler_add_process_with(
    process: ProcessArc,
    callbacks: SchedulerAdmissionCallbacks,
) -> Result<SchedulerAddPermit, SchedulerAddError> {
    let token = (callbacks.reserve)(process)?;
    Ok(SchedulerAddPermit {
        token: Some(token),
        commit: callbacks.commit,
        cancel: callbacks.cancel,
        armed: true,
    })
}

/// KSA-010: clone selects its prospective credentials before its LSM check, but
/// may install that identity only after scheduler reservation makes the child
/// Provisioning. Keep this ordering in one production helper; the returned
/// permit still owns cancellation through every later usercopy/charge failure.
pub(crate) fn prepare_clone_scheduler_add_process(
    process: ProcessArc,
    credentials: Arc<SharedCredentials>,
) -> Result<SchedulerAddPermit, SchedulerAddError> {
    let callbacks = SCHEDULER_ADMISSION
        .get()
        .copied()
        .ok_or(SchedulerAddError::Unavailable)?;
    prepare_clone_scheduler_add_process_with(process, credentials, callbacks)
}

fn prepare_clone_scheduler_add_process_with(
    process: ProcessArc,
    credentials: Arc<SharedCredentials>,
    callbacks: SchedulerAdmissionCallbacks,
) -> Result<SchedulerAddPermit, SchedulerAddError> {
    let permit = prepare_scheduler_add_process_with(Arc::clone(&process), callbacks)?;
    process
        .lock()
        .install_shared_credentials_for_clone(credentials);
    Ok(permit)
}

#[cfg(test)]
mod pid_window_tests {
    use super::*;

    #[test]
    fn gap6_pid_allocation_recycles_inside_the_window() {
        let free_all = |_: ProcessId| true;
        // Inside the window the hint advances and wraps back to 1.
        assert_eq!(pick_global_pid(5, 16, 32_768, false, free_all), Some(5));
        assert_eq!(pick_global_pid(16, 16, 32_768, false, free_all), Some(1));
        assert_eq!(
            pick_global_pid(40_000, 16, 32_768, false, free_all),
            Some(1)
        );
        // A busy prefix is skipped; the scan wraps within the window.
        let busy_below_10 = |pid: ProcessId| pid >= 10;
        assert_eq!(
            pick_global_pid(12, 16, 32_768, false, busy_below_10),
            Some(12)
        );
        assert_eq!(
            pick_global_pid(3, 16, 32_768, false, busy_below_10),
            Some(10)
        );
    }

    #[test]
    fn gap6_pid_allocation_leaves_the_window_only_when_needed() {
        // Every window PID busy: the next free PID above the window is used.
        let busy_window = |pid: ProcessId| pid >= 16;
        assert_eq!(pick_global_pid(3, 16, 32_768, false, busy_window), Some(16));
        // `extend` scans the full range from the hint even with free window PIDs.
        let free_all = |_: ProcessId| true;
        assert_eq!(pick_global_pid(20, 16, 32_768, true, free_all), Some(20));
        // Exhaustion is reported, not a fake PID.
        assert_eq!(pick_global_pid(1, 16, 64, false, |_| false), None);
        // The window never exceeds the PID range.
        assert_eq!(
            pick_global_pid(1, 1 << 20, 64, false, |pid| pid == 64),
            Some(64)
        );
    }
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod thread_group_tests {
    use super::*;

    #[test]
    fn process_construction_inherits_host_uid_without_resetting_aggregate_usage() {
        let _cpu_context = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let parent = mm::heap_admission::HeapOwner::try_new_for_uid(52001).unwrap();
        mm::heap_admission::set_current_owner(Some(parent.clone()));
        let first = pcb(52001, 1);
        let first_owner = first.lock().thread_group.heap_owner.clone();
        assert_eq!(first_owner.host_uid(), Some(52001));
        assert!(!Arc::ptr_eq(&first_owner, &parent));
        let before = parent.uid_snapshot().unwrap().used_bytes;
        assert!(before > 0, "PCB construction belongs to the caller's UID");
        mm::heap_admission::set_current_owner(Some(first_owner.clone()));
        let second = pcb(52002, 52001);
        let second_owner = second.lock().thread_group.heap_owner.clone();
        assert_eq!(second_owner.host_uid(), Some(52001));
        assert!(!Arc::ptr_eq(&first_owner, &second_owner));
        assert!(parent.uid_snapshot().unwrap().used_bytes > before);
        // New namespace mappings or an exec cannot alter the stable principal
        // stored in a thread group. CLONE_THREAD shares this exact handle.
        let thread = second.lock().thread_group.clone();
        assert!(Arc::ptr_eq(&thread.heap_owner, &second_owner));
        mm::heap_admission::set_current_owner(None);
        drop((first, second, first_owner, second_owner, thread));
        assert_eq!(parent.uid_snapshot().unwrap().used_bytes, 0);
    }

    fn pcb(pid: ProcessId, ppid: ProcessId) -> ProcessArc {
        Process::try_new_pcb(
            pid,
            ppid,
            ProcessNameSnapshot::from_parts("g1-group", ""),
            120,
        )
        .expect("G1 fixture pcb")
    }

    #[test]
    fn gap5_g1_membership_and_single_report_claim() {
        let group = ThreadGroup::new();
        assert_eq!(group.members(), 1);
        group.join_locked();
        group.join_locked();
        assert_eq!(group.members(), 3);
        assert_eq!(group.leave_locked(), 2);
        assert_eq!(group.leave_locked(), 1);
        assert!(group.claim_parent_notification());
        assert!(!group.claim_parent_notification());
    }

    #[test]
    fn gap5_g1_last_thread_reports_a_torn_down_zombie_leader_once() {
        mm::publish_heap_budgets();
        let mut table = AdmittedVec::<Option<ProcessArc>>::new(HeapClass::CoreProcess);
        table.try_reserve_exact(4).expect("G1 table");
        for _ in 0..4 {
            table
                .push_reserved(None)
                .unwrap_or_else(|_| panic!("G1 table slot"));
        }
        let leader = pcb(1, 7);
        let thread = pcb(2, 0);
        let group = Arc::clone(&leader.lock().thread_group);
        {
            let mut t = thread.lock();
            t.tgid = 1;
            t.thread_group = Arc::clone(&group);
        }
        group.join_locked();
        *table.get_mut(1).unwrap() = Some(leader.clone());
        *table.get_mut(2).unwrap() = Some(thread.clone());

        // The leader is still running: the last thread leaving reports nothing.
        assert_eq!(group.leave_locked(), 1);
        assert_eq!(claim_group_exit_report_locked(&table, 1, &group), None);

        // A zombie leader whose teardown is not published is not reportable.
        leader.lock().state = ProcessState::Zombie;
        assert_eq!(claim_group_exit_report_locked(&table, 1, &group), None);

        // Torn down: reported to the leader's parent, exactly once.
        leader.lock().teardown_done.store(true, Ordering::Release);
        assert_eq!(claim_group_exit_report_locked(&table, 1, &group), Some(7));
        assert_eq!(claim_group_exit_report_locked(&table, 1, &group), None);

        // A different group at the leader's pid is never reported.
        let other = Arc::new(ThreadGroup::new());
        assert_eq!(claim_group_exit_report_locked(&table, 1, &other), None);

        for pid in 0..4 {
            *table.get_mut(pid).unwrap() = None;
        }
    }

    #[test]
    fn single_member_child_exit_bumps_events_before_wake_after_group_shrink() {
        mm::publish_heap_budgets();
        let parent = pcb(10, 1);
        let group = Arc::clone(&parent.lock().thread_group);
        // Simulate a multi-threaded parent group that entered wait_reap_group
        // and then shrank back to its sole remaining member before notification.
        group.join_locked();
        assert_eq!(group.members(), 2);
        group.note_child_waiter(true);
        assert_eq!(group.leave_locked(), 1);

        let before_events = group.child_events();
        // Production single-member helper must advance `child_events` while
        // holding `parent.lock()` before `wake_for_child_exit`.
        {
            let mut parent_proc = parent.lock();
            parent_proc.state = ProcessState::Running;
            let (woke, returned_group, single) =
                notify_parent_pcb_for_child_exit(&mut parent_proc, 99, 1, false);
            assert!(single);
            assert!(!woke, "running parent was not blocked yet");
            assert!(Arc::ptr_eq(&returned_group, &group));
            assert_eq!(
                group.child_events(),
                before_events + 1,
                "child_events must already be visible before parent.lock() releases"
            );
        }
        group.note_child_waiter(false);
    }

    #[test]
    fn gap5_g8_last_live_member_and_zombie_leader_reaper_redirect() {
        // The live count picks exactly one last member.
        let counted = ThreadGroup::new();
        counted.join_locked();
        assert_eq!(counted.live(), 2);
        assert!(!counted.leave_live());
        assert!(counted.leave_live());

        mm::publish_heap_budgets();
        let mut table = AdmittedVec::<Option<ProcessArc>>::new(HeapClass::CoreProcess);
        table.try_reserve_exact(4).expect("G8 table");
        for _ in 0..4 {
            table
                .push_reserved(None)
                .unwrap_or_else(|_| panic!("G8 table slot"));
        }
        let leader = pcb(1, 7);
        let thread = pcb(2, 0);
        let group = Arc::clone(&leader.lock().thread_group);
        {
            let mut t = thread.lock();
            t.tgid = 1;
            t.thread_group = Arc::clone(&group);
        }
        group.join_locked();
        *table.get_mut(1).unwrap() = Some(leader.clone());
        *table.get_mut(2).unwrap() = Some(thread.clone());

        // A live candidate adopts itself.
        assert_eq!(resolve_reaper_locked(&table, 1), Some(1));

        // A leader that exited before its thread hands adoption to the thread.
        leader.lock().state = ProcessState::Zombie;
        assert!(!group.leave_live());
        assert_eq!(live_group_member_locked(&table, &group, 1), Some(2));
        assert_eq!(resolve_reaper_locked(&table, 1), Some(2));

        // Once the last thread has begun exiting there is no reaper here.
        thread.lock().state = ProcessState::Zombie;
        assert!(group.leave_live());
        assert_eq!(live_group_member_locked(&table, &group, 1), None);
        assert_eq!(resolve_reaper_locked(&table, 1), None);
        assert_eq!(resolve_reaper_locked(&table, 3), None);

        for pid in 0..4 {
            *table.get_mut(pid).unwrap() = None;
        }
    }

    #[test]
    fn gap5_g7_group_signal_is_claimed_by_exactly_one_member() {
        let leader = pcb(1, 7);
        let thread = pcb(2, 0);
        let group = Arc::clone(&leader.lock().thread_group);
        thread.lock().thread_group = Arc::clone(&group);
        let usr1 = crate::signal::Signal::SIGUSR1;
        let usr2 = crate::signal::Signal::SIGUSR2;

        // A process-directed signal is visible to every member.
        group.queue_shared(usr1.bit());
        assert_eq!(leader.lock().pending_bits(), usr1.bit());
        assert_eq!(thread.lock().pending_bits(), usr1.bit());

        // Exactly one member takes it, into its own set.
        assert!(thread.lock().claim_pending(usr1));
        assert!(!leader.lock().claim_pending(usr1));
        assert_eq!(group.shared_pending(), 0);
        assert!(thread.lock().pending_signals.is_pending(usr1));
        assert_eq!(leader.lock().pending_bits(), 0);

        // A task's own instance is claimed in place, without touching the group.
        group.queue_shared(usr2.bit());
        assert!(thread.lock().claim_pending(usr1));
        assert_eq!(group.shared_pending(), usr2.bit());

        // Discarding drops the signal from the task and the group.
        thread.lock().pending_signals.set(usr2);
        thread.lock().discard_pending(usr2);
        assert_eq!(group.shared_pending(), 0);
        assert!(!thread.lock().pending_signals.is_pending(usr2));
    }

    #[test]
    fn gap5_g7_claimed_signals_go_back_and_the_chosen_member_hands_on() {
        let leader = pcb(1, 7);
        let thread = pcb(2, 0);
        let group = Arc::clone(&leader.lock().thread_group);
        thread.lock().thread_group = Arc::clone(&group);
        let usr1 = crate::signal::Signal::SIGUSR1;
        let usr2 = crate::signal::Signal::SIGUSR2;

        // Only the member chosen for a group signal aborts its waits for it.
        group.queue_shared(usr1.bit());
        thread.lock().shared_chosen = usr1.bit();
        assert_eq!(thread.lock().wait_pending_bits(), usr1.bit());
        assert_eq!(leader.lock().wait_pending_bits(), 0);

        // A claimed signal the task then blocks goes back to the group, and the
        // task stops being the chosen member: another one must be chosen.
        {
            let mut t = thread.lock();
            assert!(t.claim_pending(usr1));
            assert_eq!(t.group_claimed, usr1.bit());
            t.blocked = usr1.bit();
            assert!(t.recalc_shared_signals(false));
            assert_eq!(t.shared_chosen, 0);
            assert_eq!(t.group_claimed, 0);
            assert!(!t.pending_signals.is_pending(usr1));
        }
        assert_eq!(group.shared_pending(), usr1.bit());

        // A thread-directed instance stays with its task.
        {
            let mut t = thread.lock();
            t.pending_signals.set(usr2);
            t.blocked |= usr2.bit();
            assert!(!t.recalc_shared_signals(false));
            assert!(t.pending_signals.is_pending(usr2));
        }
        assert_eq!(group.shared_pending(), usr1.bit());

        // A member that installs a mask letting a queued group signal through
        // becomes chosen for it (Linux set_current_blocked), and gives it up
        // while it runs a handler. Without `mark` nothing new is chosen.
        {
            let mut l = leader.lock();
            assert!(!l.recalc_shared_signals(false));
            assert_eq!(l.shared_chosen, 0);
            assert!(!l.recalc_shared_signals(true));
            assert_eq!(l.shared_chosen, usr1.bit());
            assert_eq!(l.wait_pending_bits(), usr1.bit());
            l.in_signal_handler = true;
            assert!(l.recalc_shared_signals(false));
            assert_eq!(l.shared_chosen, 0);
            l.in_signal_handler = false;
            assert!(!l.recalc_shared_signals(true));
        }

        // A claim that is delivered leaves nothing to hand back at exit, and
        // the chosen member with nothing left to take stops aborting waits.
        {
            let mut l = leader.lock();
            assert!(l.claim_pending(usr1));
            assert!(!l.recalc_shared_signals(false));
            assert_eq!(l.shared_chosen, 0);
            l.consume_own_pending(usr1);
            assert_eq!(l.group_claimed, 0);
            assert_eq!(l.return_claimed_signals(u64::MAX), 0);
        }
        assert_eq!(group.shared_pending(), 0);
    }

    #[test]
    fn seccomp_fast_path_flag_syncs_and_enforces_strict_filter() {
        mm::publish_heap_budgets();
        let proc_arc = pcb(52101, 1);
        {
            let mut proc = proc_arc.lock();
            assert!(!proc.has_seccomp_or_pledge.load(Ordering::Acquire));
            assert_eq!(
                evaluate_seccomp_locked(&proc, 57, &[0; 6]).action,
                seccomp::SeccompAction::Allow
            );

            proc.seccomp_state
                .add_filter(seccomp::strict_filter())
                .expect("strict filter");
            proc.sync_seccomp_or_pledge_flag();

            assert!(ANY_SECCOMP_OR_PLEDGE_ACTIVE.load(Ordering::Acquire));
            assert!(proc.has_seccomp_or_pledge.load(Ordering::Acquire));
            // Strict mode allows read (0) and kills fork (57).
            assert_eq!(
                evaluate_seccomp_locked(&proc, 0, &[0; 6]).action,
                seccomp::SeccompAction::Allow
            );
            assert_eq!(
                evaluate_seccomp_locked(&proc, 57, &[0; 6]).action,
                seccomp::SeccompAction::Kill
            );
        }
    }

    #[test]
    fn seccomp_fast_path_flag_enforces_pledge_state() {
        mm::publish_heap_budgets();
        let proc_arc = pcb(52102, 1);
        {
            let mut proc = proc_arc.lock();
            assert!(!proc.has_seccomp_or_pledge.load(Ordering::Acquire));
            proc.pledge_state = Some(PledgeState::new(seccomp::PledgePromises::STDIO));
            proc.sync_seccomp_or_pledge_flag();

            assert!(ANY_SECCOMP_OR_PLEDGE_ACTIVE.load(Ordering::Acquire));
            assert!(proc.has_seccomp_or_pledge.load(Ordering::Acquire));
            // STDIO allows read (0) and denies fork (57).
            assert_eq!(
                evaluate_seccomp_locked(&proc, 0, &[0; 6]).action,
                seccomp::SeccompAction::Allow
            );
            assert_eq!(
                evaluate_seccomp_locked(&proc, 57, &[0; 6]).action,
                seccomp::SeccompAction::Kill
            );

            proc.pledge_state = None;
            proc.sync_seccomp_or_pledge_flag();
            assert!(!proc.has_seccomp_or_pledge.load(Ordering::Acquire));
            assert_eq!(
                evaluate_seccomp_locked(&proc, 57, &[0; 6]).action,
                seccomp::SeccompAction::Allow
            );
        }
    }

    #[test]
    fn syscall_entry_prepare_missing_process_fails_closed() {
        match syscall_entry_prepare(usize::MAX - 1, 39, &[0; 6], None, false) {
            SyscallEntryState::MissingProcess => {}
            other => panic!("expected MissingProcess, got {:?}", other),
        }
    }

    #[test]
    fn try_new_pcb_in_place_initializes_all_fields_identically() {
        mm::publish_heap_budgets();
        let name = ProcessNameSnapshot::from_parts("inplace-pcb-test", "");
        let proc_arc = Process::try_new_pcb(52201, 42, name, 120).expect("try_new_pcb");
        {
            let proc = proc_arc.lock();
            assert_eq!(proc.pid, 52201);
            assert_eq!(proc.tid, 52201);
            assert_eq!(proc.tgid, 52201);
            assert_eq!(proc.ppid, 42);
            assert_eq!(proc.name, "inplace-pcb-test");
            assert_eq!(proc.priority, 120);
            assert_eq!(proc.dynamic_priority, 120);
            assert_eq!(proc.base_dynamic_priority, 120);
            assert_eq!(proc.state, ProcessState::Ready);
            assert!(!proc.stopped);
            assert!(!proc.fpu_used);
            assert!(!proc.has_seccomp_or_pledge.load(Ordering::Acquire));
            assert!(!proc.pending_kill.load(Ordering::Acquire));
            assert!(!proc.on_cpu.load(Ordering::Acquire));
            assert_eq!(proc.allowed_cpus, u64::MAX);
            // Verify in-place Context + FxSaveArea initialization
            assert_eq!(proc.context.rax, 0);
            assert_eq!(proc.context.rip, 0);
            assert_eq!(proc.context.rflags, 0x202);
            assert_eq!(proc.context.cs, 0x08);
            assert_eq!(proc.context.ss, 0x10);
            assert_eq!(proc.context.fx.data[0], 0x7F);
            assert_eq!(proc.context.fx.data[1], 0x03);
            assert_eq!(proc.context.fx.data[24], 0x80);
            assert_eq!(proc.context.fx.data[25], 0x1F);
            assert!(proc.context.fx.data[2..24].iter().all(|&b| b == 0));
            assert!(proc.context.fx.data[26..].iter().all(|&b| b == 0));
            // Verify in-place rlimits initialization
            assert_eq!(proc.rlimits[RLIMIT_NOFILE].rlim_cur, MAX_FD as u64);
            assert_eq!(proc.rlimits[RLIMIT_NOFILE].rlim_max, MAX_FD as u64);
            assert_eq!(proc.rlimits[RLIMIT_STACK].rlim_max, RLIM_INFINITY);
            assert_eq!(proc.rlimits[0].rlim_cur, RLIM_INFINITY);
            // Verify unprivileged nobody default credentials (R101-1)
            let creds = proc.credentials.try_read().expect("uncontended creds");
            assert_eq!(creds.uid, 65534);
            assert_eq!(creds.gid, 65534);
            assert_eq!(creds.euid, 65534);
            assert_eq!(creds.egid, 65534);
        }
        // Dropping the Arc must cleanly release both payload and outer Arc charges.
        drop(proc_arc);
    }

    #[test]
    fn try_new_pcb_uninit_arc_failure_cancels_charge_without_uninit_drop() {
        mm::publish_heap_budgets();
        // Verify that an allocation failure on `Arc::try_new_uninit_in` via a
        // single-use `ProcessArcAllocator` cleanly cancels its charge without
        // touching or dropping uninitialized `Process` memory.
        let charge_bytes = arc_charge_bytes::<OwnerCpuMutex<Process>>().expect("arc bytes");
        let charge = try_reserve_heap(HeapClass::CoreProcess, charge_bytes)
            .expect("reserve")
            .commit()
            .expect("commit");
        let allocator = ProcessArcAllocator::try_install(charge).expect("install");
        // Consume the single-use capability with a tiny allocation, then verify
        // a second `Arc::try_new_uninit_in(allocator)` fails cleanly without UB.
        let first = Arc::<u8, _>::try_new_in(1u8, allocator).expect("first alloc");
        let second = Arc::<OwnerCpuMutex<Process>, _>::try_new_uninit_in(allocator);
        assert!(
            second.is_err(),
            "second allocation on single-use ProcessArcAllocator must fail closed"
        );
        drop(first);

        // Verify inline SBO FileDescriptor (<= 40 B) stores values inline with
        // interior-mutability soundness (`UnsafeCell`) and runs Drop cleanly,
        // while oversized FileOps (> 40 B) uses the boxed HeapCharge variant.
        let drops = Arc::new(AtomicUsize::new(0));
        struct SmallFd {
            drops: Arc<AtomicUsize>,
            flags: core::sync::atomic::AtomicU32,
        }
        impl Drop for SmallFd {
            fn drop(&mut self) {
                // lint-fetch-add: allow (unit-test drop counter)
                self.drops.fetch_add(1, Ordering::AcqRel);
            }
        }
        impl FileOps for SmallFd {
            fn status_flags(&self) -> Result<u32, SyscallError> {
                Ok(self.flags.load(Ordering::Acquire))
            }
            fn set_status_flags(&self, flags: u32) -> Result<(), SyscallError> {
                self.flags.store(flags, Ordering::Release);
                Ok(())
            }
            fn clone_box(&self) -> Result<FileDescriptor, ()> {
                FileDescriptor::try_new(
                    SmallFd {
                        drops: Arc::clone(&self.drops),
                        flags: core::sync::atomic::AtomicU32::new(
                            self.flags.load(Ordering::Acquire),
                        ),
                    },
                    HeapClass::CoreProcess,
                )
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
            fn type_name(&self) -> &'static str {
                "SmallFd"
            }
        }
        struct LargeFd {
            drops: Arc<AtomicUsize>,
            _pad: [u64; 8],
        }
        impl Drop for LargeFd {
            fn drop(&mut self) {
                // lint-fetch-add: allow (unit-test drop counter)
                self.drops.fetch_add(1, Ordering::AcqRel);
            }
        }
        impl FileOps for LargeFd {
            fn clone_box(&self) -> Result<FileDescriptor, ()> {
                FileDescriptor::try_new(
                    LargeFd {
                        drops: Arc::clone(&self.drops),
                        _pad: self._pad,
                    },
                    HeapClass::CoreProcess,
                )
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
            fn type_name(&self) -> &'static str {
                "LargeFd"
            }
        }

        assert!(fd_fits_inline::<SmallFd>());
        assert!(!fd_fits_inline::<LargeFd>());

        let mut small_fd = FileDescriptor::try_new(
            SmallFd {
                drops: Arc::clone(&drops),
                flags: core::sync::atomic::AtomicU32::new(42),
            },
            HeapClass::CoreProcess,
        )
        .expect("inline SBO fd");
        assert!(
            matches!(small_fd.storage, FileDescriptorStorage::Inline { .. }),
            "small FileOps must use the inline SBO variant"
        );
        assert_eq!(small_fd.type_name(), "SmallFd");
        assert_eq!(small_fd.status_flags().unwrap(), 42);
        // Exercise interior mutability through `&FileDescriptor` (`UnsafeCell` backing).
        small_fd.set_status_flags(99).unwrap();
        assert_eq!(small_fd.status_flags().unwrap(), 99);
        assert_eq!(
            small_fd
                .as_any_mut()
                .downcast_mut::<SmallFd>()
                .unwrap()
                .flags
                .load(Ordering::Acquire),
            99
        );
        let small_clone = small_fd.try_clone().expect("inline SBO clone");
        assert!(matches!(
            small_clone.storage,
            FileDescriptorStorage::Inline { .. }
        ));
        assert_eq!(small_clone.status_flags().unwrap(), 99);
        drop(small_fd);
        drop(small_clone);
        assert_eq!(drops.load(Ordering::Acquire), 2);

        let large_fd = FileDescriptor::try_new(
            LargeFd {
                drops: Arc::clone(&drops),
                _pad: [0; 8],
            },
            HeapClass::CoreProcess,
        )
        .expect("boxed fd");
        assert!(
            matches!(large_fd.storage, FileDescriptorStorage::Boxed { .. }),
            "oversized FileOps must use the boxed HeapCharge variant"
        );
        drop(large_fd);
        assert_eq!(drops.load(Ordering::Acquire), 3);
    }

    #[test]
    fn gap5_exec_handoff_gate_order_and_thread_state() {
        mm::publish_heap_budgets();
        let leader = pcb(1, 7);
        let thread = pcb(2, 0);
        let usr1 = crate::signal::Signal::SIGUSR1;
        let usr2 = crate::signal::Signal::SIGUSR2;
        let (thread_files, state) = {
            let mut t = thread.lock();
            t.blocked = usr2.bit();
            t.pending_signals.set(usr1);
            t.rlimits[0].rlim_cur = 77;
            t.seccomp_generation = 5;
            // The handoff holds its own owner count of the table.
            t.files.lock().add_owner();
            let state = HandoffThreadState {
                blocked: t.blocked,
                pending: t.pending_signals.bits(),
                rlimits: t.rlimits,
                allowed_cpus: t.allowed_cpus,
                seccomp_state: t.seccomp_state.try_clone().expect("seccomp clone"),
                seccomp_generation: t.seccomp_generation,
                pledge_state: None,
                spec_ctrl_flags: t.spec_ctrl_flags.load(Ordering::Acquire),
                pid_ns_for_children: t.pid_ns_for_children.clone(),
                files: Some(Arc::clone(&t.files)),
                fs: Some(Arc::clone(&t.fs)),
                exec_former_tid: t.pid,
                exec_former_tid_in_tracer_ns: None,
                ptrace_transfer: None,
            };
            (Arc::clone(&t.files), state)
        };
        {
            let mut l = leader.lock();
            l.pending_signals.set(usr2);
            assert_eq!(
                syscall_safe_point_locked(&mut l, true),
                SyscallSafePoint::Continue
            );
            assert!(!wait_abort_locked(&l));
            l.exec_handoff = Some(
                ExecHandoff::try_new(
                    crate::elf_loader::ExecImage::new(),
                    Vec::new(),
                    Vec::new(),
                    b"/usr/bin/script".to_vec(),
                    Some(
                        PreparedExePath::try_new("/mnt/test/bin/busybox", None).expect("exe_path"),
                    ),
                    state,
                    None,
                    0x7FFF_FFFF_E000,
                )
                .expect("handoff"),
            );
            // lint-fetch-add: allow (at most one pending handoff per group)
            EXEC_HANDOFFS_PENDING.fetch_add(1, Ordering::AcqRel);
            // A pending handoff interrupts waits, and runs only on a bound frame.
            assert!(wait_abort_locked(&l));
            assert_eq!(
                syscall_safe_point_locked(&mut l, false),
                SyscallSafePoint::Continue
            );
            assert_eq!(
                syscall_safe_point_locked(&mut l, true),
                SyscallSafePoint::ExecHandoff
            );
            // A posted fatal exit always wins, and is consumed once.
            l.pending_exit_code.store(137, Ordering::Relaxed);
            l.pending_kill.store(true, Ordering::Release);
            assert_eq!(
                syscall_safe_point_locked(&mut l, true),
                SyscallSafePoint::Exit(137)
            );
            assert_eq!(
                syscall_safe_point_locked(&mut l, true),
                SyscallSafePoint::ExecHandoff
            );
            // A stop cannot park a leader that holds a handoff.
            assert!(!try_mark_job_control_stopped_locked(&mut l));
            assert!(!l.stopped);
        }
        assert!(matches!(poll_exec_handoff(&leader), HandoffPoll::Pending));

        // Taking it installs the exec'ing thread's state and fd table.
        let taken = take_exec_handoff(&leader).expect("pending handoff");
        assert!(taken.elf_data.is_empty());
        assert_eq!(
            taken.exe_path.as_ref().map(|p| p.entry.as_str()),
            Some("/mnt/test/bin/busybox")
        );
        assert!(matches!(poll_exec_handoff(&leader), HandoffPoll::Taken));
        assert!(take_exec_handoff(&leader).is_none());
        {
            let l = leader.lock();
            assert!(!wait_abort_locked(&l));
            assert_eq!(l.blocked, usr2.bit());
            assert_eq!(l.pending_signals.bits(), usr1.bit());
            assert_eq!(l.rlimits[0].rlim_cur, 77);
            // Bumped past both tasks' generations, never back (review F9).
            assert_eq!(l.seccomp_generation, 6);
            assert!(Arc::ptr_eq(&l.files, &thread_files));
        }
        assert_eq!(thread_files.lock().owners(), 2);
    }

    #[test]
    fn gap5_exec_handoff_returns_to_the_publisher_when_the_leader_dies() {
        mm::publish_heap_budgets();
        let leader = pcb(1, 7);
        let state = {
            let l = leader.lock();
            HandoffThreadState {
                blocked: 0,
                pending: 0,
                rlimits: l.rlimits,
                allowed_cpus: l.allowed_cpus,
                seccomp_state: l.seccomp_state.try_clone().expect("seccomp clone"),
                seccomp_generation: 0,
                pledge_state: None,
                spec_ctrl_flags: 0,
                pid_ns_for_children: l.pid_ns_for_children.clone(),
                files: None,
                fs: None,
                exec_former_tid: l.pid,
                exec_former_tid_in_tracer_ns: None,
                ptrace_transfer: None,
            }
        };
        let group = Arc::clone(&leader.lock().thread_group);
        {
            let mut l = leader.lock();
            assert!(leader_accepts_exec_handoff(&l, 1, &group));
            l.exec_handoff = Some(
                ExecHandoff::try_new(
                    crate::elf_loader::ExecImage::new(),
                    Vec::new(),
                    Vec::new(),
                    b"/exec".to_vec(),
                    None,
                    state,
                    None,
                    0x7FFF_FFFF_E000,
                )
                .expect("handoff"),
            );
            // lint-fetch-add: allow (at most one pending handoff per group)
            EXEC_HANDOFFS_PENDING.fetch_add(1, Ordering::AcqRel);
            // One handoff at a time; none for a leader that is leaving.
            assert!(!leader_accepts_exec_handoff(&l, 1, &group));
            l.group_live = false;
        }
        match poll_exec_handoff(&leader) {
            HandoffPoll::Abandoned(Some(handoff)) => {
                assert!(handoff.exe_path.is_none());
            }
            other => panic!("expected the handoff back, got {:?}", other),
        }
        assert!(leader.lock().exec_handoff.is_none());
        assert!(!leader_accepts_exec_handoff(&leader.lock(), 1, &group));
    }

    #[test]
    fn gap5_exec_drain_closes_the_group_until_released() {
        let group = ThreadGroup::new();
        assert!(!group.closed());
        assert!(group.try_begin_exec_drain());
        assert!(group.closed());
        // One drain at a time.
        assert!(!group.try_begin_exec_drain());
        group.end_exec_drain();
        assert!(!group.closed());
        // Ending a drain never reopens an exiting group.
        assert!(group.try_begin_exec_drain());
        group.exiting.store(true, Ordering::Release);
        group.end_exec_drain();
        assert!(group.closed());
    }

    #[test]
    fn gap5_process_directed_signal_skips_a_dying_sibling() {
        mm::publish_heap_budgets();
        let mut table = AdmittedVec::<Option<ProcessArc>>::new(HeapClass::CoreProcess);
        table.try_reserve_exact(4).expect("G7 table");
        for _ in 0..4 {
            table
                .push_reserved(None)
                .unwrap_or_else(|_| panic!("G7 table slot"));
        }
        const BIT: u64 = 1 << 9;
        let leader = pcb(1, 7);
        let dying = pcb(2, 0);
        let live = pcb(3, 0);
        let group = Arc::clone(&leader.lock().thread_group);
        for thread in [&dying, &live] {
            let mut t = thread.lock();
            t.tgid = 1;
            t.thread_group = Arc::clone(&group);
            group.join_locked();
        }
        leader.lock().blocked = BIT;
        dying.lock().pending_kill.store(true, Ordering::Release);
        *table.get_mut(1).unwrap() = Some(leader.clone());
        *table.get_mut(2).unwrap() = Some(dying.clone());
        *table.get_mut(3).unwrap() = Some(live.clone());

        // The leader blocks the signal: the live sibling gets it, not the one
        // with a posted fatal exit that precedes it in the table.
        assert_eq!(
            select_process_directed_target_locked(&table, 1, &group, BIT),
            3
        );

        // Every other member is dying: the signal waits on the named leader.
        live.lock().pending_kill.store(true, Ordering::Release);
        assert_eq!(
            select_process_directed_target_locked(&table, 1, &group, BIT),
            1
        );

        // A named task that does not block the signal keeps it.
        leader.lock().blocked = 0;
        assert_eq!(
            select_process_directed_target_locked(&table, 1, &group, BIT),
            1
        );

        // A named sibling with a posted exit is passed over too.
        assert_eq!(
            select_process_directed_target_locked(&table, 2, &group, BIT),
            1
        );

        // During the exec drain only the leader is chosen, even when it blocks
        // the signal and a named sibling (not yet marked) does not.
        live.lock().pending_kill.store(false, Ordering::Release);
        leader.lock().blocked = BIT;
        assert!(group.try_begin_exec_drain());
        assert_eq!(
            select_process_directed_target_locked(&table, 3, &group, BIT),
            1
        );
        group.end_exec_drain();
        assert_eq!(
            select_process_directed_target_locked(&table, 3, &group, BIT),
            3
        );

        // A named member inside a handler cannot take a caught signal until it
        // returns: a member that can is preferred, and with none the named
        // member still keeps it.
        leader.lock().blocked = 0;
        live.lock().in_signal_handler = true;
        assert_eq!(
            select_process_directed_target_locked(&table, 3, &group, BIT),
            1
        );
        leader.lock().in_signal_handler = true;
        assert_eq!(
            select_process_directed_target_locked(&table, 3, &group, BIT),
            3
        );

        for pid in 0..4 {
            *table.get_mut(pid).unwrap() = None;
        }
    }
}

#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
mod clone_credential_admission_tests {
    extern crate std;
    use super::*;

    fn identity() -> Arc<SharedCredentials> {
        Arc::new(SharedCredentials::new(Credentials::with_ids(
            70001, 70002, 70001, 70002,
        )))
    }

    fn child() -> ProcessArc {
        Process::try_new_pcb(
            0x4101,
            1,
            ProcessNameSnapshot::from_parts("clone-admission", ""),
            120,
        )
        .expect("clone admission fixture")
    }

    fn reserve(process: ProcessArc) -> Result<SchedulerAddToken, SchedulerAddError> {
        let (pid, generation, priority) = {
            let mut child = process.lock();
            assert_eq!(child.state, ProcessState::Ready);
            assert_eq!(child.try_credentials_read().unwrap().uid, 65534);
            child.state = ProcessState::Provisioning;
            (child.pid, child.generation, child.dynamic_priority)
        };
        Ok(SchedulerAddToken {
            cpu_id: 0,
            priority,
            pid,
            generation,
            process,
        })
    }

    fn commit(token: SchedulerAddToken) {
        let mut child = token.process.lock();
        assert_eq!((child.pid, child.generation), (token.pid, token.generation));
        assert_eq!(child.state, ProcessState::Provisioning);
        assert_eq!(child.try_credentials_read().unwrap().uid, 70001);
        child.publish_ready_at(1);
        child.exit_code = Some(-10); // Observation of this exact callback target.
    }

    fn cancel(token: SchedulerAddToken) {
        let mut child = token.process.lock();
        assert_eq!((child.pid, child.generation), (token.pid, token.generation));
        assert_eq!(child.state, ProcessState::Provisioning);
        child.exit_code = Some(-11);
    }

    fn callbacks() -> SchedulerAdmissionCallbacks {
        SchedulerAdmissionCallbacks {
            reserve,
            commit,
            cancel,
        }
    }

    #[test]
    fn credential_lifecycle_reserves_before_private_or_shared_install() {
        let parent_identity = identity();
        for shared in [false, true] {
            let child = child();
            let selected = if shared {
                Arc::clone(&parent_identity)
            } else {
                identity()
            };
            assert_eq!(Arc::ptr_eq(&selected, &parent_identity), shared);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    child
                        .lock()
                        .install_shared_credentials_for_clone(Arc::clone(&selected));
                }))
                .is_err(),
                "Ready children must reject early installation"
            );
            let permit = prepare_clone_scheduler_add_process_with(
                Arc::clone(&child),
                Arc::clone(&selected),
                callbacks(),
            )
            .expect("actual reserve-then-install helper");
            assert_eq!(child.lock().state, ProcessState::Provisioning);
            assert!(Arc::ptr_eq(&child.lock().shared_credentials(), &selected));
            assert_eq!(child.lock().exit_code, None);
            permit.commit();
            assert_eq!(child.lock().state, ProcessState::Ready);
            assert_eq!(child.lock().exit_code, Some(-10));
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    child
                        .lock()
                        .install_shared_credentials_for_clone(identity());
                }))
                .is_err(),
                "committed children must reject identity replacement"
            );
        }
    }

    #[test]
    fn credential_lifecycle_refusal_and_cancel_keep_child_unrunnable() {
        fn refuse(process: ProcessArc) -> Result<SchedulerAddToken, SchedulerAddError> {
            // A real queue allocation can fail after Ready -> Provisioning.
            let token = reserve(process)?;
            drop(token);
            Err(SchedulerAddError::NoMemory)
        }
        let child = child();
        let original = child.lock().shared_credentials();
        let mut denied = callbacks();
        denied.reserve = refuse;
        assert!(matches!(
            prepare_clone_scheduler_add_process_with(Arc::clone(&child), identity(), denied,),
            Err(SchedulerAddError::NoMemory)
        ));
        assert!(Arc::ptr_eq(&child.lock().shared_credentials(), &original));
        assert_eq!(child.lock().state, ProcessState::Provisioning);
        assert_eq!(child.lock().exit_code, None);
        drop(child);

        let child = self::child();
        let selected = identity();
        let permit = prepare_clone_scheduler_add_process_with(
            Arc::clone(&child),
            Arc::clone(&selected),
            callbacks(),
        )
        .unwrap();
        drop(permit);
        assert_eq!(child.lock().state, ProcessState::Provisioning);
        assert_eq!(child.lock().exit_code, Some(-11));
        assert!(Arc::ptr_eq(&child.lock().shared_credentials(), &selected));
    }
}

/// Hosted fixtures use real published PCBs and actual unscheduled teardown;
/// only physical stacks/address spaces and scheduler registration are absent.
#[cfg(all(test, feature = "host_harness", not(target_os = "none")))]
pub(crate) mod child_creation_test_support {
    use super::*;
    static SERIAL: Mutex<()> = Mutex::new(());

    pub(crate) struct Fixture {
        pub parent: ProcessArc,
        pub child: ProcessArc,
        _serial: spin::MutexGuard<'static, ()>,
    }

    impl Fixture {
        pub fn new() -> Self {
            let serial = SERIAL.lock();
            let parent_pid = {
                let table = PROCESS_TABLE.lock();
                (768..1024)
                    .find(|pid| {
                        table.get(*pid).is_none_or(Option::is_none)
                            && table.get(*pid + 1).is_none_or(Option::is_none)
                    })
                    .expect("unused child-creation fixture slots")
            };
            let child_pid = parent_pid + 1;
            let parent = Process::try_new_pcb(
                parent_pid,
                1,
                ProcessNameSnapshot::from_parts("creation-parent", ""),
                120,
            )
            .unwrap();
            let child = Process::try_new_pcb(
                child_pid,
                parent_pid,
                ProcessNameSnapshot::from_parts("creation-child", ""),
                120,
            )
            .unwrap();
            {
                let mut parent = parent.lock();
                parent.children.try_reserve_exact(1).unwrap();
                parent.children.push_reserved(child_pid).unwrap();
            }
            // At the early fork/clone identity gate descriptors may already be
            // inherited, but cgroup FD charges have not been acquired. Calling
            // initialize_standard_fds here would charge a lifecycle phase the
            // production pre-identity fork cleanup deliberately never undoes.
            let descriptors: [FileDescriptor; 3] = core::array::from_fn(|fd| {
                FileDescriptor::try_new(ConsoleFile { readable: fd == 0 }, HeapClass::CoreProcess)
                    .expect("uncharged inherited descriptor fixture")
            });
            {
                let child = child.lock();
                {
                    let mut files = child.files.lock();
                    files
                        .fd_table
                        .ensure_capacity_for(descriptors.len())
                        .unwrap();
                    for (fd, descriptor) in descriptors.into_iter().enumerate() {
                        files
                            .fd_table
                            .insert_unique_reserved(fd as i32, descriptor)
                            .unwrap_or_else(|_| panic!("prepared inherited descriptor slot"));
                    }
                }
                assert_eq!(child.total_fd_charge_count(), 0);
            }
            {
                let mut table = PROCESS_TABLE.lock();
                if table.len() <= child_pid {
                    let missing = child_pid + 1 - table.len();
                    table.try_reserve_exact(missing).unwrap();
                    while table.len() <= child_pid {
                        table.push_reserved(None).unwrap();
                    }
                }
                assert!(table[parent_pid].is_none() && table[child_pid].is_none());
                table[parent_pid] = Some(Arc::clone(&parent));
                table[child_pid] = Some(Arc::clone(&child));
            }
            Self {
                parent,
                child,
                _serial: serial,
            }
        }

        pub fn pids(&self) -> (ProcessId, ProcessId) {
            (self.parent.lock().pid, self.child.lock().pid)
        }

        pub fn assert_child_removed(&self) {
            let (_, child_pid) = self.pids();
            assert!(get_process(child_pid).is_none());
            assert!(!self.parent.lock().children.contains(&child_pid));
            assert!(self.child.lock().files.lock().fd_table.is_empty());
            assert_eq!(self.child.lock().total_fd_charge_count(), 0);
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let (parent_pid, child_pid) = self.pids();
            self.parent.lock().children.retain(|pid| *pid != child_pid);
            cleanup_unscheduled_process(child_pid);
            cleanup_unscheduled_process(parent_pid);
        }
    }
}

/// C3 (#90): write a TID to the user word at `addr` in the active address
/// space, as Linux `put_user` does for `clear_child_tid`, `CLONE_PARENT_SETTID`
/// and `CLONE_CHILD_SETTID`.
///
/// Aligned words require a single store even when siblings are writing them.
/// Misaligned pointers retain the legacy byte-wise copy.
pub(crate) fn store_user_tid_word(addr: usize, tid: u32) -> Result<(), ()> {
    use crate::usercopy::{copy_to_user_safe, write_user_u32_atomic, UserAddr};

    if addr & (core::mem::align_of::<u32>() - 1) == 0 {
        write_user_u32_atomic(UserAddr::new(addr), tid)
    } else {
        copy_to_user_safe(addr as *mut u8, &tid.to_ne_bytes())
    }
}

/// 通知 futex 唤醒等待者
///
/// 由线程退出时调用，用于 clear_child_tid 机制
fn notify_futex_wake(tgid: ProcessId, uaddr: usize, max_wake: usize) -> usize {
    if let Some(cb) = FUTEX_WAKE.get().copied() {
        cb(tgid, uaddr, max_wake)
    } else {
        0
    }
}

/// E.5 Cpuset: Register callback for task joining a cpuset
///
/// Called by sched::cpuset during initialization to register its task_joined function.
pub fn register_cpuset_task_joined(callback: CpusetTaskJoinedCallback) {
    let _ = CPUSET_TASK_JOINED.call_once(|| callback);
}

/// E.5 Cpuset: Register callback for task leaving a cpuset
///
/// Called by sched::cpuset during initialization to register its task_left function.
pub fn register_cpuset_task_left(callback: CpusetTaskLeftCallback) {
    let _ = CPUSET_TASK_LEFT.call_once(|| callback);
}

/// E.5 Cpuset: Notify that a task joined a cpuset
///
/// Called when a new process is created via fork/clone.
pub fn notify_cpuset_task_joined(cpuset_id: u32) {
    if let Some(cb) = CPUSET_TASK_JOINED.get().copied() {
        cb(cpuset_id);
    }
}

/// E.5 Cpuset: Notify that a task left a cpuset
///
/// Called when a process exits.
pub fn notify_cpuset_task_left(cpuset_id: u32) {
    if let Some(cb) = CPUSET_TASK_LEFT.get().copied() {
        cb(cpuset_id);
    }
}

/// H.3 KPTI: Register callback to update per-CPU GS-addressable CR3 pair.
///
/// Called by main kernel during initialization to bridge kernel_core → arch.
/// The callback is `arch::arch_set_kpti_cr3s`.
pub fn register_kpti_cr3_callback(callback: KptiCr3UpdateCallback) {
    KPTI_CR3_UPDATE.call_once(|| callback);
}

/// H.3 KPTI: Update per-CPU GS-addressable CR3 pair via registered callback.
///
/// No-op if the callback has not been registered (early boot or KPTI disabled).
fn notify_kpti_cr3_update(user_cr3: u64, kernel_cr3: u64) {
    if let Some(cb) = KPTI_CR3_UPDATE.get().copied() {
        cb(user_cr3, kernel_cr3);
    }
}

// R155-6 FIX: Deferred IRQ termination queue.
// Timer IRQ handlers cannot safely run terminate_process() (blocking locks,
// heap allocation, deep call stack) on the interrupt stack. Instead, they
// enqueue the (pid, exit_code) here. The caller provisionally marks the exact
// PCB Zombie only after the slot claim succeeds; the next process-context
// drain_deferred_irq_terminates() call performs the full cleanup.
const MAX_DEFERRED_IRQ_KILLS: usize = 8;
static DEFERRED_IRQ_KILL_PIDS: [AtomicU64; MAX_DEFERRED_IRQ_KILLS] =
    [const { AtomicU64::new(0) }; MAX_DEFERRED_IRQ_KILLS];
static DEFERRED_IRQ_KILL_CODES: [AtomicI32; MAX_DEFERRED_IRQ_KILLS] =
    [const { AtomicI32::new(0) }; MAX_DEFERRED_IRQ_KILLS];
static DEFERRED_IRQ_KILL_PENDING: AtomicBool = AtomicBool::new(false);

// R170-5 FIX: scheduler-visibility companion set for IRQ-deferred kills,
// index-paired with DEFERRED_IRQ_KILL_PIDS. The R169-9 skip-predicate used to
// scan DEFERRED_IRQ_KILL_PIDS directly, but the drain's exactly-once `swap(0)`
// claim cleared that membership BEFORE `terminate_process` published `Zombie`
// — re-opening a [swap → Zombie] window on SMP where another CPU's scheduler
// saw `state == Ready && !is_pending_irq_kill` and re-selected the halting
// victim into its IRQs-off no-return halt loop (R170-5).
//
// Lifecycle: `defer_irq_terminate` CAS-claims NONRUNNABLE[i] FIRST (this is
// the slot-ownership claim; DEFERRED[i] then gets a plain store — invariant:
// DEFERRED[i] != 0 ⟹ NONRUNNABLE[i] == the same pid, established before the
// kill is drain-visible, so there is no publication gap and no rollback
// path). `is_pending_irq_kill` scans THIS set, whose membership spans
// [defer → Zombie-publish]. The entry is cleared by `terminate_process`
// ITSELF (value-keyed CAS, `clear_irq_kill_nonrunnable`) immediately after
// the Zombie store — strictly BEFORE `teardown_done` is published and before
// any internal `force_reschedule`, so a reaped-and-recycled pid can NEVER
// inherit a stale membership (recycling requires reap, which requires
// `Zombie && teardown_done`, which the clear precedes on the terminating
// thread). That kills the unbounded recycled-pid scheduler-skip the
// clear-after-terminate variant suffered from.
static IRQ_KILL_NONRUNNABLE_PIDS: [AtomicU64; MAX_DEFERRED_IRQ_KILLS] =
    [const { AtomicU64::new(0) }; MAX_DEFERRED_IRQ_KILLS];
/// Count of active (non-zero) entries in `IRQ_KILL_NONRUNNABLE_PIDS`.
/// Incremented with SeqCst before claiming a slot and decremented with Release
/// only after clearing a slot, so `count == 0` (Acquire) guarantees an empty set.
static IRQ_KILL_NONRUNNABLE_COUNT: AtomicUsize = AtomicUsize::new(0);

fn defer_irq_terminate(pid: ProcessId, exit_code: i32) -> bool {
    // Bounded active-slot counter (<= MAX_DEFERRED_IRQ_KILLS + concurrent callers).
    // lint-fetch-add: allow
    IRQ_KILL_NONRUNNABLE_COUNT.fetch_add(1, Ordering::SeqCst);
    for i in 0..MAX_DEFERRED_IRQ_KILLS {
        // R170-5 FIX: the NONRUNNABLE entry IS the slot claim (CAS) and is
        // published BEFORE the drain-visible DEFERRED store, so the scheduler
        // skip-predicate covers the kill from the instant it can be drained.
        if IRQ_KILL_NONRUNNABLE_PIDS[i].load(Ordering::Relaxed) == 0
            && IRQ_KILL_NONRUNNABLE_PIDS[i]
                .compare_exchange(0, pid as u64, Ordering::Release, Ordering::Relaxed)
                .is_ok()
        {
            // Store exit code BEFORE publishing the PID to the drain so a
            // concurrent swap can never read a stale code. The slot is OURS
            // (NONRUNNABLE claim), so plain stores suffice here.
            DEFERRED_IRQ_KILL_CODES[i].store(exit_code, Ordering::Relaxed);
            DEFERRED_IRQ_KILL_PIDS[i].store(pid as u64, Ordering::Release);
            DEFERRED_IRQ_KILL_PENDING.store(true, Ordering::Release);
            crate::scheduler_hook::notify_deferred_work(
                crate::scheduler_hook::DEFERRED_BIT_IRQ_TERMINATES,
            );
            return true;
        }
    }
    IRQ_KILL_NONRUNNABLE_COUNT.fetch_sub(1, Ordering::Release);
    false
}

/// R170-5 FIX: drop `pid` from the IRQ-kill non-runnable set. Called by
/// `terminate_process` (the teardown-claim WINNER) immediately after the
/// `Zombie` publish and strictly before `teardown_done` — see the set's doc.
/// Value-keyed CAS so a slot already re-claimed for a DIFFERENT pid is never
/// erased; iterates all slots so a hypothetical double-defer of one pid
/// cannot strand a duplicate entry. Lock-free; takes no locks.
fn clear_irq_kill_nonrunnable(pid: ProcessId) {
    if IRQ_KILL_NONRUNNABLE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let pid_raw = pid as u64;
    for i in 0..MAX_DEFERRED_IRQ_KILLS {
        if IRQ_KILL_NONRUNNABLE_PIDS[i]
            .compare_exchange(pid_raw, 0, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            IRQ_KILL_NONRUNNABLE_COUNT.fetch_sub(1, Ordering::Release);
        }
    }
}

/// R169-9 FIX: lock-free membership test for the IRQ-deferred-kill set.
///
/// A task killed from IRQ context (`defer_irq_terminate`) is queued for teardown
/// but may not yet be `Zombie` — if the IRQ path's `try_lock` to set `Zombie`
/// failed, the scheduler would otherwise re-select the still-`Ready` task and
/// resume it into its no-return `loop { hlt() }` (IRQs disabled), wedging the CPU
/// on UP before the deferred drain runs. The scheduler consults this predicate so
/// such a task is never selected; it idles via the scheduler (IRQs enabled) until
/// `drain_deferred_irq_terminates` → `terminate_process` marks it `Zombie` and the
/// reaper frees it.
///
/// R170-5 FIX: scans `IRQ_KILL_NONRUNNABLE_PIDS` (not the drain-claim set), so
/// membership now spans [defer → `Zombie`-publish] instead of [defer →
/// drain-`swap(0)`] — closing the SMP window where the drain's claim cleared
/// the predicate BEFORE `terminate_process` published `Zombie` and another
/// CPU could select/steal the still-`Ready` victim. Every scheduler admission
/// point checks this together with `state == Ready` under the held PCB lock,
/// so post-clear observers see `Zombie` (the clear is program-ordered after
/// the Zombie store's lock release on the terminating thread).
///
/// Lock-free (8 `Acquire` loads, no locks / no allocation), so it is safe to call
/// while holding the ready-queue and PCB locks.
pub fn is_pending_irq_kill(pid: ProcessId) -> bool {
    // 0 is the empty-slot marker (and a reserved pid), never a schedulable task.
    if pid == 0 || IRQ_KILL_NONRUNNABLE_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let pid_raw = pid as u64;
    for i in 0..MAX_DEFERRED_IRQ_KILLS {
        if IRQ_KILL_NONRUNNABLE_PIDS[i].load(Ordering::Acquire) == pid_raw {
            return true;
        }
    }
    false
}

/// R171 FIX (F2/F3): process-context kill predicate for INTERRUPTIBLE blocking
/// syscalls (accept/recv/pipe/stdin/wait/futex). True iff `pid` has a pending
/// kill that a blocking wait must observe and abort on (return EINTR /
/// self-terminate) instead of re-parking forever (the "unkillable blocked task"
/// class).
///
/// Predicate = `pending_kill` ONLY. `pending_kill` is set by
/// `request_process_exit` / `exit_group` (request_exit_group_atomic) BEFORE the
/// target is unblocked, so a woken blocked task observes it; the syscall
/// epilogue's `take_pending_process_exit` then turns it into REAL termination.
/// This is the ONLY kill path that reaches a task BLOCKED in a syscall.
///
/// We deliberately DO NOT consult `is_pending_irq_kill` (the IRQ-deferred path):
/// its tasks are reaped by `drain_deferred_irq_terminates` (terminate_process)
/// and skipped by the scheduler — NOT by the syscall epilogue. Returning EINTR
/// for such a task would unwind to an epilogue that does NOT terminate it
/// (`take_pending_process_exit` consumes only `pending_kill`), letting it resume
/// briefly in userspace before the drain reaps it (Codex R171 slice-2 finding).
/// A blocked-in-syscall task is never the target of `defer_irq_terminate` anyway
/// (that fires from IRQ context against a RUNNING task), so this is also a
/// no-op-removal in practice. `thread_group.exiting` is excluded for the same
/// epilogue-mismatch reason (it would yield a spurious EINTR that never
/// terminates — a livelock).
///
/// GAP-5 exec step 2: a group leader's own pending exec handoff also aborts.
/// Unlike `exiting`, the epilogue consumes it: `syscall_return_safe_point`
/// runs the exec on the frame saved at entry, and failing that the next
/// syscall entry does. The leader takes the handoff out of its PCB before its
/// exec drain, so its own drain wait does not see it.
///
/// Process-context ONLY: it takes PROCESS_TABLE via `get_process`. NEVER call it
/// from IRQ / timer-tick context (use `try_get_process` there instead).
pub fn wait_should_abort(pid: ProcessId) -> bool {
    match get_process(pid) {
        Some(arc) => wait_abort_locked(&arc.lock()),
        None => false,
    }
}

/// `wait_should_abort` through an already-held PCB guard: a posted fatal
/// exit, or an exec handed to this leader. Also the arm check of waits that
/// ignore handler signals (killable PI futex waits).
pub fn wait_abort_locked(proc: &Process) -> bool {
    proc.pending_kill.load(Ordering::Acquire) || proc.exec_handoff.is_some()
}

/// M4-1b: pack a wait generation into a per-PCB timeout marker.
///
/// `0` is the "no marker" sentinel; a live marker is `(generation << 1) | 1`.
/// The low tag bit makes `0` unambiguous even when the generation itself is 0
/// (the `ipc::sync::WaitQueue` `wait_generation` counter starts at 0). The top
/// bit is shifted out, so two generations differing by exactly 2^63 alias —
/// unreachable within the sub-tick window a marker lives.
#[inline]
pub fn pack_timeout_marker(generation: u64) -> u64 {
    (generation << 1) | 1
}

/// M4-1b: atomically read-and-clear a per-PCB timeout marker, applying the exact
/// generation semantics of the retired `consume_timeout` / `consume_timeout_flag`
/// BTreeMap helpers.
///
/// `swap(0, AcqRel)` is a single op (no load-then-store TOCTOU): it ALWAYS clears
/// any residue — reproducing the old `stored <= expected => remove` stale-drop —
/// and reports a timeout ONLY on an exact `(packed >> 1) == expected` match
/// (a stored generation `> expected` is impossible: one in-flight wait per PCB).
/// The caller MUST hold the proc lock across this swap (it is the synchronizing
/// edge that pairs with the IRQ-side store-under-proc-lock); any future lock-free
/// reader of the field must add its own Acquire.
#[inline]
fn consume_timeout_marker(field: &AtomicU64, expected: u64) -> bool {
    let raw = field.swap(0, Ordering::AcqRel);
    if raw & 1 == 0 {
        return false; // no marker
    }
    (raw >> 1) == expected
}

/// M4-1b: consume the per-PCB SOCKET-wait timeout marker for `pid`.
///
/// Process-context ONLY: it takes PROCESS_TABLE via `get_process` and then the
/// proc lock. NEVER call from IRQ / timer-tick context — a blocking PROCESS_TABLE
/// acquire in IRQ is the very R151-5 deadlock class this item is reducing. All
/// callers are socket-wait epilogues (process context). Returns true iff a
/// timeout for exactly this `(pid, expected)` wait was pending; clears the marker
/// either way.
pub fn consume_socket_timeout(pid: ProcessId, expected: u64) -> bool {
    match get_process(pid) {
        Some(arc) => consume_timeout_marker(&arc.lock().socket_timeout_marker, expected),
        None => false,
    }
}

/// M4-1b: consume the per-PCB WaitQueue timeout marker for `pid` (twin of
/// `consume_socket_timeout`). Process-context ONLY — same PROCESS_TABLE-in-IRQ
/// prohibition. All callers are `WaitQueue::wait_with_timeout` epilogues.
pub fn consume_wq_timeout(pid: ProcessId, expected: u64) -> bool {
    match get_process(pid) {
        Some(arc) => consume_timeout_marker(&arc.lock().wq_timeout_marker, expected),
        None => false,
    }
}

/// M1-02: pure decision core for the queue-free timer-IRQ wake — SHARED by
/// `wq_timeout_wake_by_seq` (production) and `run_timeout_marker_self_test` so the
/// IRQ wake predicate is unit-testable without an SMP timer race. A timer fires a
/// wake IFF its `seq` still matches the PCB's currently-blocked timed wait
/// (`active_wait_seq`) AND the task is still `Blocked` (a normal wake or kill that
/// already flipped it `Ready` must not be re-timed-out).
#[inline]
pub fn decide_wq_timeout(active_seq: u64, timer_seq: u64, blocked: bool) -> bool {
    active_seq == timer_seq && blocked
}

/// M1-02: queue-free `ipc::sync::WaitQueue` timeout wake, invoked from the
/// timer-tick IRQ drain.
///
/// REPLACES the deleted `WaitQueue::timeout_wake`, which dereferenced a `WaitQueue`
/// pointer smuggled through the timer table — a real SMP use-after-free (a
/// concurrent `FUTEX_WAKE` + `cleanup_empty_bucket` could free the heap
/// `Arc<WaitQueue>` between the drain's lock-dropped Phase-1 copy and the Phase-2
/// deref). Here the IRQ touches ONLY per-PCB state (no `WaitQueue`, no
/// `self.waiters`), so the dangling-pointer class is structurally impossible.
///
/// IRQ-safe: `try_get_process` + `try_lock` only — it NEVER blocks PROCESS_TABLE or
/// the proc lock in IRQ context. The waiter is removed from its `WaitQueue.waiters`
/// by its OWN epilogue (the wakee self-dequeues on the timeout path), not here.
///
/// The marker store-Release precedes `state = Ready`, both inside ONE held proc-lock
/// critical section: the proc-lock release/acquire hand-off (NOT the atomic) is the
/// marker-before-wake edge the epilogue honors (the M4-1b lesson). `active_wait_seq`
/// is only ever accessed under the proc lock, so `Relaxed` is sufficient.
///
/// Returns `true` when the timer entry is DONE (woke the exact wait, OR it is stale
/// / the PCB is gone / already woken) so the drain removes it; returns `false` ONLY
/// on genuine contention (PROCESS_TABLE or the proc lock held elsewhere) so the
/// drain defers it to the next tick (deadline still expired). The lock-acquired
/// seq-mismatch path returning `true` is what makes a duplicate cross-CPU Phase-1
/// copy idempotent: the first copy clears `active_wait_seq`, the second sees the
/// mismatch and drops as a no-op.
pub fn wq_timeout_wake_by_seq(pid: ProcessId, seq: u64, marker_gen: u64) -> bool {
    match try_get_process(pid) {
        // PROCESS_TABLE contended — defer, do NOT drop the timer.
        None => false,
        // PCB gone (killed / reaped) — drop the stale timer.
        Some(None) => true,
        Some(Some(proc_arc)) => {
            if let Some(mut proc) = proc_arc.try_lock() {
                if decide_wq_timeout(
                    proc.active_wait_seq.load(Ordering::Relaxed),
                    seq,
                    proc.state == ProcessState::Blocked,
                ) {
                    proc.wq_timeout_marker
                        .store(pack_timeout_marker(marker_gen), Ordering::Release);
                    proc.enter_ready_at(crate::get_ticks());
                    proc.active_wait_seq.store(0, Ordering::Relaxed);
                }
                // Lock acquired: an exact hit woke the wait; a mismatch means the
                // timer is stale / already-woken (a duplicate cross-CPU copy, or a
                // normal wake beat us). Either way the entry is complete — drop it.
                true
            } else {
                // Proc lock held (e.g. a concurrent wake) — defer to the next tick.
                false
            }
        }
    }
}

/// M4-1b: in-kernel self-test for the per-PCB timeout-marker mechanism. The
/// marker logic is invisible to a green build/boot (no boot test drives a real
/// timeout-vs-wake cross-field race), so this is the tripwire for the high-value
/// mis-wires: a bare-generation encoding that aliases wq-gen-0 with "no marker",
/// a missing `swap` on some exit path (a leak across waits), a wrong-field read,
/// or a broken exact-generation compare. Panics on failure; surfaced by
/// `make test` / `make boot-check` via the serial log.
pub fn run_timeout_marker_self_test() {
    // (1) ENCODING / SENTINEL: pack(0) must NOT be 0 (else wq generation 0 would
    // be indistinguishable from "no marker"); the tag bit must round-trip.
    assert_eq!(
        pack_timeout_marker(0),
        1,
        "pack(0) must set the tag bit, != 0"
    );
    assert_eq!(pack_timeout_marker(5), 11, "pack(5) == (5<<1)|1");
    assert_eq!(pack_timeout_marker(0) >> 1, 0, "decode(pack(0)) == 0");
    assert_eq!(pack_timeout_marker(5) >> 1, 5, "decode(pack(5)) == 5");

    let field = AtomicU64::new(0);

    // (2) EXACT-GEN + TOTAL STALE-DROP (reproduces old `<=`-clears + `==`-reports):
    field.store(pack_timeout_marker(5), Ordering::Relaxed);
    assert!(
        !consume_timeout_marker(&field, 7),
        "stored 5, expect 7 => not timed out"
    );
    assert_eq!(
        field.load(Ordering::Relaxed),
        0,
        "stale-low residue is cleared by swap"
    );
    field.store(pack_timeout_marker(5), Ordering::Relaxed);
    assert!(
        consume_timeout_marker(&field, 5),
        "stored 5, expect 5 => timed out"
    );
    assert_eq!(
        field.load(Ordering::Relaxed),
        0,
        "exact match clears the marker"
    );
    field.store(pack_timeout_marker(5), Ordering::Relaxed);
    assert!(
        !consume_timeout_marker(&field, 3),
        "stored 5, expect 3 => not timed out (no panic)"
    );
    assert_eq!(
        field.load(Ordering::Relaxed),
        0,
        "stale-high-than-expected residue cleared"
    );

    // (3) NO MARKER: a never-set field consumes to false without underflow.
    assert!(
        !consume_timeout_marker(&field, 0),
        "absent marker => false (gen 0)"
    );
    assert!(
        !consume_timeout_marker(&field, 42),
        "absent marker => false"
    );

    // (4) NO-LEAK ACROSS SEQUENTIAL WAITS: wait A times out and is consumed;
    // wait B never times out and MUST observe a clean field (Woken, not a stale
    // TimedOut from A).
    field.store(pack_timeout_marker(100), Ordering::Relaxed); // wait A's timer fires
    assert!(
        consume_timeout_marker(&field, 100),
        "wait A reports TimedOut"
    );
    assert!(
        !consume_timeout_marker(&field, 101),
        "wait B (no timer) reports Woken, no leak"
    );

    // (5) ENTRY-CLEAR neutralizes any residue (the born-clean belt).
    field.store(pack_timeout_marker(7), Ordering::Relaxed);
    field.store(0, Ordering::Relaxed); // entry-clear
    assert_eq!(
        field.load(Ordering::Relaxed),
        0,
        "entry-clear zeroes the field"
    );
    assert!(
        !consume_timeout_marker(&field, 7),
        "post entry-clear: no timeout"
    );

    // (6) TWO-FIELD ISOLATION: consuming the socket field must NOT disturb the wq
    // field — catches a copy-paste wrong-field read between the two markers.
    let socket_field = AtomicU64::new(pack_timeout_marker(9));
    let wq_field = AtomicU64::new(pack_timeout_marker(9));
    assert!(
        consume_timeout_marker(&socket_field, 9),
        "socket field consumes"
    );
    assert_eq!(
        socket_field.load(Ordering::Relaxed),
        0,
        "socket field cleared"
    );
    assert_eq!(
        wq_field.load(Ordering::Relaxed),
        pack_timeout_marker(9),
        "wq field UNTOUCHED by socket consume (two independent fields)"
    );
    assert!(
        consume_timeout_marker(&wq_field, 9),
        "wq field still consumable"
    );

    // (7) FORK CLEANLINESS: a freshly constructed PCB is born-clean on both fields
    // (defends the fork.rs explicit-zero + Process::new default).
    let child = Process::new(424242, 1, String::from("m4_1b_selftest"), 10);
    assert_eq!(
        child.socket_timeout_marker.load(Ordering::Relaxed),
        0,
        "child socket marker born-clean"
    );
    assert_eq!(
        child.wq_timeout_marker.load(Ordering::Relaxed),
        0,
        "child wq marker born-clean"
    );
    // M0 #5 (1b-2): a fresh PCB carries NO inherited syscall-frame binding — a stale
    // parent frame_ptr republished into a child would redirect the wrong kernel stack.
    assert_eq!(child.saved_frame_ptr, 0, "child saved_frame_ptr born-clean");
    assert_eq!(
        child.saved_frame_owner, 0,
        "child saved_frame_owner born-clean"
    );

    // (8) M1-02: queue-free IRQ-wake DECISION CORE. `decide_wq_timeout` is the exact
    // predicate `wq_timeout_wake_by_seq` uses under the proc lock; table-test it so a
    // future edit that breaks the seq/Blocked gate (waking the wrong wait, or a stale
    // timer flipping a non-blocked task Ready) fails HERE, not in an SMP timer-vs-wake
    // race a green boot never exercises.
    assert!(decide_wq_timeout(7, 7, true), "match seq + Blocked => fire");
    assert!(
        !decide_wq_timeout(7, 8, true),
        "seq mismatch (stale / other-queue wait) => no fire"
    );
    assert!(
        !decide_wq_timeout(7, 7, false),
        "already-Ready (normal-woken / killed) => no fire"
    );
    assert!(
        !decide_wq_timeout(0, 5, true),
        "a no-active-wait PCB (active_seq=0 sentinel) is never matched by an allocated timer (seq>=1)"
    );

    // (9) M1-02: the global wait-seq allocator is monotonic, distinct per call, and
    // never returns the reserved 0 sentinel (so an allocated seq can never alias the
    // born-clean active_wait_seq value).
    let s1 = alloc_wait_seq();
    let s2 = alloc_wait_seq();
    assert!(
        s1 != 0 && s2 != 0,
        "alloc_wait_seq never returns the 0 sentinel"
    );
    assert!(s2 != s1, "alloc_wait_seq is distinct per call");

    // (10) M1-02: a fresh PCB is born-clean on active_wait_seq (no inherited timed-wait
    // token); pairs with the fork.rs explicit-zero tripwire and Process::new default.
    assert_eq!(
        child.active_wait_seq.load(Ordering::Relaxed),
        0,
        "child active_wait_seq born-clean"
    );

    kprintln!("[selftest] run_timeout_marker_self_test: OK (M4-1b + M1-02)");
}

pub fn drain_deferred_irq_terminates() {
    // Read before the swap, as in `drain_thread_autoreap`.
    if !DEFERRED_IRQ_KILL_PENDING.load(Ordering::Acquire)
        || !DEFERRED_IRQ_KILL_PENDING.swap(false, Ordering::AcqRel)
    {
        return;
    }
    let mut still_running = false;
    for i in 0..MAX_DEFERRED_IRQ_KILLS {
        // Inspect before the exactly-once CAS claim so an active handoff can
        // remain queued without transiently losing scheduler visibility.
        // scheduler-visibility membership — that lives in
        // IRQ_KILL_NONRUNNABLE_PIDS and is cleared by terminate_process itself
        // right after the Zombie publish, so the [swap → Zombie] window is no
        // longer scheduler-visible. This drain does NOT touch NONRUNNABLE.
        let pid_raw = DEFERRED_IRQ_KILL_PIDS[i].load(Ordering::Acquire);
        if pid_raw == 0 {
            continue;
        }

        // A timer-kill handoff may still be executing on this task's kernel
        // stack. Leave both queue and NONRUNNABLE membership intact until the
        // scheduler publishes on_cpu=false after saving its context.
        let on_cpu = get_process(pid_raw as ProcessId)
            .map(|proc| proc.lock().on_cpu.load(Ordering::Acquire))
            .unwrap_or(false);
        if on_cpu {
            still_running = true;
            continue;
        }

        if DEFERRED_IRQ_KILL_PIDS[i]
            .compare_exchange(pid_raw, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let code = DEFERRED_IRQ_KILL_CODES[i].load(Ordering::Relaxed);
            terminate_process(pid_raw as ProcessId, code);
        }
    }
    if still_running {
        DEFERRED_IRQ_KILL_PENDING.store(true, Ordering::Release);
        crate::scheduler_hook::notify_deferred_work(
            crate::scheduler_hook::DEFERRED_BIT_IRQ_TERMINATES,
        );
    }
}

/// R117-1 FIX: Centralized self-termination primitive.
///
/// Terminates the current process and enters a safe no-return halt loop.
/// All teardown temporaries unwind before scheduling. CR3 changes to boot page
/// tables, then the scheduler saves this task and selects another task or the
/// CPU's parked bootstrap context. The on_cpu gate keeps this stack alive until
/// the actual restore has completed on a different stack. Contended handoffs
/// retry using STI/HLT on boot CR3 while the original stack remains protected.
///
/// # Panics
///
/// This function never returns (`-> !`).
/// GAP-5 slice 4 G2: terminate the current task for a fatal outcome (fatal
/// default signal, user fault, seccomp kill, bad signal frame) and end its
/// whole thread group. Same contract as `terminate_self_and_halt`; plain
/// `exit` keeps using that one and leaves sibling threads running.
pub fn terminate_group_self_and_halt(pid: ProcessId, exit_code: i32) -> ! {
    if let Some(process) = get_process(pid) {
        let mut p = process.lock();
        p.group_fatal = true;
    }
    terminate_self_and_halt(pid, exit_code)
}

/// Maximum bounded spin-retry attempts in `terminate_self_and_halt()` before
/// falling back to `sti; hlt` when `force_reschedule_from_irq()` bails on
/// transient `PROCESS_TABLE` / PCB `try_lock` contention during SMP exit waves.
const TERMINAL_SWITCH_SPIN_RETRIES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TerminalSwitchRetryAction {
    SpinBriefly,
    HaltUntilInterrupt,
}

#[inline]
const fn terminal_switch_retry_action(attempt: usize) -> TerminalSwitchRetryAction {
    if attempt < TERMINAL_SWITCH_SPIN_RETRIES {
        TerminalSwitchRetryAction::SpinBriefly
    } else {
        TerminalSwitchRetryAction::HaltUntilInterrupt
    }
}

/// Whether `notify_parent_of_group_exit()` should defer the single-threaded
/// parent's `wake_for_child_exit()` to `finish_pending_prev()` ->
/// `wake_reaper_after_switch()`.
///
/// Safe strictly when the exiting group leader is currently executing on THIS
/// CPU (`self_exit_on_cpu == true`) and the parent is a single-member thread
/// group (`single_member_parent == true`): `terminate_self_and_halt()` is about
/// to switch off this CPU and run `finish_pending_prev()`, which clears
/// `on_cpu`/`switch_reap_pending` and wakes the parent once the child is truly
/// reapable. Deferring avoids a premature wake that forces a redundant `waitpid`
/// iteration and double `halt_blocked_wait()` while `SIGCHLD` delivery and
/// `child_events` accounting remain immediate.
#[inline]
const fn should_defer_parent_reap_wake(self_exit_on_cpu: bool, single_member_parent: bool) -> bool {
    self_exit_on_cpu && single_member_parent
}

pub fn terminate_self_and_halt(pid: ProcessId, exit_code: i32) -> ! {
    // GAP-5 PI review D2-1: run the teardown with interrupts enabled, as
    // `sys_exit` does. Exception exits (user #PF, #GP, ..., the #NM/#DB
    // pending-kill exits) and the stop barrier arrive with IF=0, and the
    // teardown's futex exit work spins on futex, wait-queue, table and PCB
    // locks: with IF=0 this CPU could not acknowledge a TLB shootdown whose
    // initiator waits for it while it, or a task it waits for, holds one of
    // those locks. Kernel code is not preempted (the timer reschedules only
    // on a return to user mode), and the halt loop below enables interrupts
    // anyway; the teardown never returns to the interrupted context.
    x86_64::instructions::interrupts::enable();
    terminate_process(pid, exit_code);

    // R117-1 FIX: Disable interrupts immediately after marking Zombie.
    // Without this, timer IRQs push frames onto the zombie's kernel stack,
    // and RCU grace periods can complete (quiescent state on timer IRQ),
    // allowing a concurrent reaper to free the stack via cleanup_zombie().
    x86_64::instructions::interrupts::disable();

    // R117-1 FIX: Switch to boot CR3 (kernel-global page table cached at init).
    // The zombie's user page tables may be freed by a concurrent reaper on
    // another CPU. Switching to BOOT_CR3 ensures no stale TLB entries reference
    // freed page table frames.
    activate_memory_space(0, Some(0));
    // Bounded selection can legitimately bail on transient `try_lock`
    // contention (`PROCESS_TABLE`, PCB, ready queue, or `finish_pending_prev`).
    // Spin-retry briefly with interrupts momentarily unmasked (so TLB shootdowns
    // and reschedule IPIs are serviced promptly and cannot deadlock lock
    // holders) before falling back to `sti; hlt`, avoiding a full 1 ms timer
    // tick stall on every contended SMP exit wave. Reaping stays gated by
    // `on_cpu`, so this stack remains live until the scheduler has durably
    // saved it and `finish_pending_prev()` clears the publication.
    let mut attempt = 0usize;
    loop {
        crate::force_reschedule_from_irq();
        match terminal_switch_retry_action(attempt) {
            TerminalSwitchRetryAction::SpinBriefly => {
                attempt += 1;
                x86_64::instructions::interrupts::enable();
                core::hint::spin_loop();
                x86_64::instructions::interrupts::disable();
            }
            TerminalSwitchRetryAction::HaltUntilInterrupt => {
                attempt = 0;
                x86_64::instructions::interrupts::enable_and_hlt();
                x86_64::instructions::interrupts::disable();
            }
        }
    }
}

/// Terminate a process and transition it to Zombie state.
///
/// # Process Lifecycle Contract (H.0.7 + H.0.9)
///
/// **SAFETY:** This function may ONLY be called when the target process is:
///   1. The currently-executing process on this CPU (`current_pid() == Some(pid)`), OR
///   2. A process that has never been scheduled (pre-scheduler child during clone error cleanup).
///
/// **NO-RETURN RULE (H.0.9):** When terminating self (case 1), the caller MUST
/// enter a no-return halt loop after this call (`force_reschedule()` + `loop { hlt() }`).
/// Returning to the caller (especially via IRET in exception handlers) allows the zombie
/// to continue executing on freed page tables — use-after-free.
///
/// Calling `terminate_process()` on a process that may be running on another CPU
/// causes use-after-free: FPU state, cgroup accounting, kernel stack, and other
/// resources are freed while the remote CPU may still be using them.
///
/// For remote termination, use `request_process_exit()` which sets a pending-kill
/// flag that the target consumes at its next syscall return or timer IRQ safe point.
///
/// # Callers (audited H.0.9):
/// - `sys_exit()` — self + halt loop
/// - `sys_exit_group()` — self + halt loop (siblings use `request_process_exit`)
/// - `send_signal_inner()` fatal path — self + halt loop (remote uses `request_process_exit`)
/// - Interrupt/exception handlers — self + halt loop (`handle_user_exception`, page_fault, usercopy)
/// - Timer IRQ pending_kill check — self + halt loop
/// - Seccomp Kill/Trap — self + halt loop
/// - `syscall_bad_return()` — self + halt loop (fn -> !)
/// - Syscall return pending_kill check — self + halt loop
/// - `sys_fork()`/`sys_clone()` LSM denial on fork-based child — remote, never-scheduled
///   (safe: no CPU has ever run this process; followed immediately by `cleanup_zombie()`)
/// - `sys_clone()` no-CLONE_VM PID translation failure — remote, never-scheduled
///   (safe: same reasoning; followed immediately by `cleanup_zombie()`)
/// - `drain_deferred_irq_terminates()` — remote, `current_pid() != pid` (the
///   draining CPU's current task is NOT the dying pid). R171-S-R170-5-01: because of
///   this caller class the namespace init-death cascade MUST be deferred-only
///   (`request_process_exit` / `force_remote_kill`, NEVER `send_signal_inner`'s
///   no-return self branch) so a cascade victim that happens to be the draining
///   CPU's current task cannot abandon this teardown before `teardown_done`.
///
/// Pre-scheduler children created via `create_process()` (sys_clone CLONE_VM error paths,
/// main-path LSM rollback) use `cleanup_unscheduled_process()` instead, which avoids
/// cross-subsystem detach on never-joined cgroup/cpuset/IPC subsystems.
pub fn terminate_process(pid: ProcessId, exit_code: i32) {
    bump_syscall_slow_event_seq();
    bump_fs_ctx_mutation_seq();
    let mut teardown_completed = false;
    if let Some(process) = get_process(pid) {
        let children_to_reparent: AdmittedVec<ProcessId>;
        let dropped_ptrace_reports: AdmittedVec<PtraceExitReport>;
        let parent_pid: ProcessId;
        let clear_child_tid: u64;
        let tgid: ProcessId;
        let generation: u64;
        let robust_owner_tid: ProcessId;
        let memory_space: usize;
        // R25-7 FIX: Save credentials for LSM exit hook
        let lsm_uid: u32;
        let lsm_gid: u32;
        let lsm_euid: u32;
        let lsm_egid: u32;
        // F.1: Save namespace info for cleanup
        let pid_ns_chain: AdmittedVec<crate::pid_namespace::PidNamespaceMembership>;
        // F.2: Save cgroup_id for task detachment
        let cgroup_id: crate::cgroup::CgroupId;
        // R170-3: (tag, ns) of any contention-deferred CPU-quota debt, taken
        // (read + zero) under the PCB lock below and flushed after it drops.
        let quota_debt: (crate::cgroup::CgroupId, u64);
        // G.1: Save watchdog handle for unregistration
        let watchdog_handle: Option<WatchdogHandle>;
        // GAP-5 slice 4 G2: the group to end with this task, if its exit is fatal.
        let fatal_group: Option<Arc<ThreadGroup>>;
        // GAP-5 G8: this task's group, and whether it is the group's last live member.
        let own_group: Arc<ThreadGroup>;
        let last_live: bool;
        let mut dropped_handoff: Option<Box<ExecHandoff>> = None;
        let retarget_group: Option<Arc<ThreadGroup>>;
        let mut handoff_fds = AdmittedMap::new(HeapClass::CoreProcess);
        let exit_fds: AdmittedMap<i32, FileDescriptor>;
        let vfork_parent: Option<ProcessId>;
        let detached_tracer: Option<(
            ProcessId,
            u64,
            ProcessId,
            crate::pid_namespace::ExitPidIdentity,
            Arc<crate::user_namespace::UserNamespace>,
            u8,
        )>;
        let mut creds_for_exit_uid: Option<Arc<SharedCredentials>> = None;
        let mut captured_exit_uid: Option<u32> = None;
        let had_ptrace_attachments: bool;
        // RF184-1: Removed mmap_snapshot (allocation-free validation)

        {
            let mut proc = process.lock();
            // R169-9 FIX (supersedes the R159-5 state guard): `state` is no longer
            // the exactly-once teardown arbiter — the IRQ-deferred kill path may
            // pre-set `Zombie` before the FIRST real teardown runs, and treating
            // that pre-set Zombie as "already torn down" skipped teardown entirely
            // (the R169-9 cgroup/ns/fd charge leak). Two guards now:
            //  (1) `Terminated` stays a HARD fast-return: the unscheduled-child
            //      error paths (`cleanup_unscheduled_process`) mark a PCB
            //      `Terminated` while it is briefly still in the table; a stray
            //      terminate here must NOT re-run teardown.
            //  (2) the exactly-once teardown CLAIM (`teardown_claimed`) is the sole
            //      teardown-skip arbiter — the first caller to win runs the heavy
            //      teardown; concurrent drain + signal delivery on the same pid
            //      serialize on it (stronger than the old guard: a pre-set Zombie
            //      no longer suppresses the first teardown, double-teardown is
            //      still blocked, so cgroup fetch_sub underflow / double
            //      detach_pid_chain cannot occur).
            if proc.state == ProcessState::Terminated {
                return;
            }
            if proc
                .teardown_claimed
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return;
            }
            proc.state = ProcessState::Zombie;
            proc.exit_code = Some(exit_code);
            parent_pid = proc.ppid;
            vfork_parent = proc.vfork_parent.take();
            let detached_tracer_pid = proc.tracer_pid.take();
            let mut tracer_handoff_meta: Option<(ProcessId, u64)> = None;
            if let Some(tpid) = detached_tracer_pid {
                let tgen = proc.tracer_generation;
                proc.tracer_generation = 0;
                proc.ptrace_privileged_attach = false;
                proc.ptrace_options = 0;
                proc.ptrace_seized = false;
                proc.ptrace_syscall_stop = false;
                proc.ptrace_single_step = false;
                proc.ptrace_forced_tf = false;
                proc.ptrace_request_stop_sig = 0;
                proc.ptrace_stop_event_code = 0;
                proc.ptrace_stopped = false;
                proc.ptrace_stop_pending = false;
                proc.ptrace_stop_seq = 0;
                proc.ptrace_stop_sig = 0;
                proc.ptrace_irq_rip_rflags.clear();
                proc.ptrace_injected_sig = None;
                proc.ptrace_injected_siginfo = None;
                proc.ptrace_deferred_sig = None;
                proc.ptrace_interrupt_restart = false;
                proc.ptrace_syscall_orig_valid = false;
                proc.ptrace_in_group_stop = false;
                proc.ptrace_in_signal_stop = false;
                proc.ptrace_listening = false;
                proc.ptrace_interrupt_pending = false;
                proc.ptrace_group_stop_sig = 0;
                proc.ptrace_siginfo_valid = false;
                proc.ptrace_siginfo_uid_pending = false;
                proc.ptrace_disarm_tf = false;
                if proc.ptrace_restart_deadline.take().is_some() {
                    dec_active_ptrace_restart_deadlines();
                }
                if tgen != 0 {
                    // Mark in-flight handoff until teardown checks thread-group
                    // parentage and either enqueues a non-child `PtraceExitReport`
                    // or releases `ACTIVE_PTRACE_COUNT` before `teardown_done`.
                    // Also reserve the zombie leader BEFORE pushing the report
                    // so a concurrent tracer consume/exit can cleanly release it.
                    proc.ptrace_exit_tracer = Some((tpid, tgen));
                    if proc.tgid == pid {
                        proc.ptrace_exit_pending_reap = true;
                    }
                    tracer_handoff_meta = Some((tpid, tgen));
                } else {
                    dec_active_ptrace_count();
                }
            }
            proc.ptrace_irq_rip_rflags.clear();
            had_ptrace_attachments = proc.ptrace_attached_count > 0;
            proc.ptrace_attached_count = 0;
            dropped_ptrace_reports = core::mem::replace(
                &mut proc.ptrace_exit_reports,
                AdmittedVec::new(HeapClass::CoreProcess),
            );
            // R158-10 FIX: take() instead of clone()+clear() — avoids infallible alloc on exit.
            children_to_reparent =
                core::mem::replace(&mut proc.children, AdmittedVec::new(HeapClass::CoreProcess));
            // 获取 clear_child_tid 信息用于线程退出通知
            clear_child_tid = proc.clear_child_tid;
            tgid = proc.tgid;
            generation = proc.generation;
            robust_owner_tid =
                crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain).unwrap_or(pid);
            memory_space = proc.memory_space;
            // 清除 clear_child_tid 避免重复处理
            proc.clear_child_tid = 0;
            // R25-7 + R39-3 FIX: Capture credentials from shared structure
            {
                if let Some(creds) = proc.credentials.try_read() {
                    lsm_uid = creds.uid;
                    lsm_gid = creds.gid;
                    lsm_euid = creds.euid;
                    lsm_egid = creds.egid;
                    captured_exit_uid = Some(creds.uid);
                } else {
                    // Teardown cannot wait while holding the PCB. An in-flight
                    // credential writer makes the subject unavailable, so use
                    // the unprivileged overflow identity for fail-closed exit
                    // mediation, while cloning the shared credentials handle to
                    // read the real UID outside the PCB lock before publishing
                    // `teardown_done`.
                    lsm_uid = 65534;
                    lsm_gid = 65534;
                    lsm_euid = 65534;
                    lsm_egid = 65534;
                    creds_for_exit_uid = Some(Arc::clone(&proc.credentials));
                }
            } // Drop creds read guard before mutable access below
            if let Some(uid) = captured_exit_uid {
                proc.exit_uid = uid;
            }
            // RF180-16: transfer the admitted chain; a dying task no longer
            // needs namespace visibility and teardown must not allocate.
            proc.exit_pid_identity = crate::pid_namespace::ExitPidIdentity::capture(
                proc.pid_ns_chain
                    .iter()
                    .map(|member| (member.ns.id().raw(), member.pid)),
            );
            detached_tracer = tracer_handoff_meta.map(|(tpid, tgen)| {
                (
                    tpid,
                    tgen,
                    proc.thread_group.pgid(),
                    proc.exit_pid_identity,
                    Arc::clone(&proc.user_ns),
                    proc.term_sig,
                )
            });
            // GAP-5 G8: leave the live set exactly once. A leader that exits
            // before its last thread keeps its PID-namespace identity (its tgid
            // stays resolvable for kill(2), a namespace init stays the init);
            // the group's last live member detaches it (see below).
            last_live = if core::mem::take(&mut proc.group_live) {
                proc.thread_group.leave_live()
            } else {
                true
            };
            // GAP-5 G7 (review D3): group signals this task claimed but never
            // delivered go back to the group, and if it was the member chosen
            // for them another one is chosen below.
            let returned = proc.return_claimed_signals(u64::MAX);
            let chosen = core::mem::take(&mut proc.shared_chosen) != 0;
            retarget_group = (returned != 0 || chosen).then(|| Arc::clone(&proc.thread_group));
            // GAP-5 exec step 2 (review F5/F6): a handoff this leader never
            // took is dropped now, not when the zombie is reaped; its fd-table
            // owner count goes back first (descriptors drop after the lock).
            if let Some(handoff) = take_handoff_locked(&mut proc) {
                if let Some(files) = handoff.thread.files.as_ref() {
                    handoff_fds = release_files_owner_locked(&proc, files);
                }
                dropped_handoff = Some(handoff);
            }
            // POSIX exit_files(2) semantics: close this task's file descriptors
            // when transitioning to Zombie (before parent waitpid/reap) so pipes,
            // FIFOs, and sockets observe EOF immediately (required by shell $(...)
            // command substitution and popen()). `files_released` keeps
            // `free_process_resources()` idempotent at reap time.
            exit_fds = if core::mem::replace(&mut proc.files_released, true) {
                AdmittedMap::new(HeapClass::CoreProcess)
            } else {
                let files = Arc::clone(&proc.files);
                release_files_owner_locked(&proc, &files)
            };
            own_group = Arc::clone(&proc.thread_group);
            pid_ns_chain = if !last_live && proc.tgid == pid {
                AdmittedVec::new(HeapClass::CoreProcess)
            } else {
                core::mem::replace(
                    &mut proc.pid_ns_chain,
                    AdmittedVec::new(HeapClass::CoreProcess),
                )
            };
            // F.2: Copy cgroup_id for detachment
            cgroup_id = proc.cgroup_id;
            // R170-3 FIX: take (read + zero) the deferred quota debt in this
            // SAME critical section — a concurrent on_clock_tick on another
            // CPU serializes on this PCB lock, so it can never re-fold the ns
            // taken here (any ticks it folds AFTER this point are dropped:
            // bounded by the [take → deschedule] window of a dying task).
            quota_debt = (proc.cpu_quota_debt_cgid, proc.cpu_quota_debt_ns);
            proc.cpu_quota_debt_ns = 0;
            // G.1: Take watchdog handle (process no longer needs it)
            watchdog_handle = proc.watchdog_handle.take();
            fatal_group =
                core::mem::take(&mut proc.group_fatal).then(|| Arc::clone(&proc.thread_group));

            // RF184-1 FIX: Removed mmap_snapshot to eliminate infallible allocation on exit.
            // Instead, validate clear_child_tid directly under mm lock at write time (below).
            // This is allocation-free and preserves TOCTOU protection.
        }
        if let Some(mut handoff) = dropped_handoff {
            let former_tid = handoff.thread.exec_former_tid;
            if let Some(transfer) = handoff.thread.ptrace_transfer.take() {
                restore_or_release_ptrace_transfer(former_tid, transfer);
            }
            drop(handoff);
        }
        drop(handoff_fds);
        drop(exit_fds);
        if let Some(group) = retarget_group {
            retarget_shared_signals(pid, &group);
        }

        // R170-5 FIX: drop the pid from the IRQ-kill non-runnable set NOW —
        // immediately after the Zombie publish (the scheduler skip is taken
        // over by `state == Zombie`, checked under the same PCB lock) and
        // strictly BEFORE `teardown_done` is published or any internal
        // `force_reschedule` runs. Pid recycling requires reap, which requires
        // `Zombie && teardown_done`; the clear precedes `teardown_done` on
        // this thread, so a recycled pid can never inherit a stale membership
        // (the unbounded recycled-pid scheduler-skip the clear-after-
        // terminate variant suffered from). Only the teardown-claim WINNER
        // reaches this point — the early returns above leave the membership
        // for the winner to clear. Invariant carried (pre-existing,
        // Codex-verified): a deferred pid reaches terminate_process
        // exclusively via the drain (remote kills route through
        // pending_kill → defer; the direct terminate callers are
        // never-scheduled-child cleanups that are never deferred).
        clear_irq_kill_nonrunnable(pid);

        // Test marks belong to this task lifetime, not a future recycled PID.
        // Only the teardown winner gets here, before teardown_done/reaping.
        #[cfg(feature = "syscall_test")]
        {
            lsm::syscall_test::clear_task(pid);
            crate::fork::cow_test::clear(pid);
            crate::fork::shared_fault_test::clear(pid);
            crate::fork::shared_release_test::clear(pid, generation);
        }

        // GAP-5 slice 4 G2: a fatal outcome ends the whole thread group. Publish
        // `exiting` (no new thread can join) and post the same exit to every
        // other live member, as exit_group does. Process context, no lock held;
        // a lone member skips the table scan inside request_exit_group_atomic.
        if let Some(group) = fatal_group {
            group.exiting.store(true, Ordering::Release);
            let _ = request_exit_group_atomic(pid, &group, exit_code);
        }

        // HIGH-3 / U34-1: walk and release userspace robust futexes while the
        // dying task's address space is still retained. This callback is
        // deliberately before deferred reaping/free_process_resources(); the
        // post-reap IPC callback cannot safely dereference the user list.
        notify_robust_futex_cleanup(pid, tgid, generation, robust_owner_tid);

        // R170-3 FIX: land the taken contention-deferred quota debt on its
        // origin cgroup (process context — the blocking walk is legal here).
        crate::cgroup::flush_cpu_quota_debt(
            quota_debt.0,
            quota_debt.1,
            time::current_timestamp_ms().saturating_mul(1_000_000),
        );

        // G.1 Observability: Unregister watchdog before any other cleanup.
        // This must happen early to prevent false hung-task alerts during teardown.
        if let Some(handle) = watchdog_handle {
            if unregister_watchdog(&handle).is_err() {
                debug_assert!(false, "live process carried a stale watchdog handle");
            }
        }

        // R25-7 FIX: Call LSM task_exit hook for forced terminations (kill/seccomp paths)
        // This ensures policy can track ALL process exits, not just normal sys_exit
        let lsm_ctx = LsmProcessCtx::new(pid, tgid, lsm_uid, lsm_gid, lsm_euid, lsm_egid);
        let _ = lsm::hook_task_exit(&lsm_ctx, exit_code);

        // F.2: Detach from cgroup (decrement task count)
        // This must happen before other cleanup to maintain correct stats
        if let Some(cgroup) = crate::cgroup::lookup_cgroup(cgroup_id) {
            let _ = cgroup.detach_task(pid as u64);
        }

        // R69-2 FIX: Clear FPU ownership on all CPUs to prevent use-after-free.
        // If this process was the FPU owner on any CPU, its FPU state would be saved
        // to the PCB which is about to be deallocated. Clear ownership now.
        cpu_local::clear_fpu_owner_all_cpus(pid);

        // R104-2 FIX: Keep PID 1 completion oracles and abnormal exits always
        // logged; downgrade routine non-init clean exits to Debug to eliminate
        // IRQ-masked global serial spinlock contention on thread-churn bursts.
        if should_klog_process_exit_always(pid, exit_code) {
            klog_always!("Process {} terminated with exit code {}", pid, exit_code);
        } else {
            klog!(
                Debug,
                "Process {} terminated with exit code {}",
                pid,
                exit_code
            );
        }
        // TD-SERIAL-1: record the IRQ-masked serial holds for the gates
        // (cycles per ms from the TSC over the BSP's serviced ticks; masked
        // intervals that lose ticks make this an upper bound).
        if pid == 1 {
            if let Some(stats) = drivers::vga_buffer::serial_hold_stats() {
                let per_ms = crate::time::tsc_since_boot() / crate::time::get_ticks().max(1);
                klog_always!(
                "TD-SERIAL-1: longest serial hold {} TSC cycles (~{} us, {} bytes); {} holds, {} bytes, {} cycles/byte; holds >= 2^18/2^20/2^22/2^24 cycles: {}/{}/{}/{}; {} cycles/ms",
                stats.max_tsc,
                stats.max_tsc.saturating_mul(1000) / per_ms.max(1),
                stats.max_bytes,
                stats.holds,
                stats.bytes,
                stats.tsc / stats.bytes.max(1),
                stats.over[0],
                stats.over[1],
                stats.over[2],
                stats.over[3],
                per_ms
            );
            }
        }

        // GAP-5 G8: the group's last live member takes over a leader identity
        // the leader left behind when it exited first.
        let leader_chain = if last_live && tgid != pid {
            take_deferred_leader_chain(tgid, &own_group)
        } else {
            AdmittedVec::new(HeapClass::CoreProcess)
        };

        // F.1 PID Namespace: Handle init death cascade
        //
        // If this process is the init (PID 1) of any namespace, all other processes
        // in that namespace must be killed (SIGKILL). This is Linux semantics.
        // GAP-5 G8: the cascade belongs to the init *process*: it runs when its
        // last live member exits, under the group id (an init is always a group
        // leader), never when the first of several threads does.
        if last_live {
            // Wake any poll/select/epoll waiters watching a pidfd for this thread group.
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::PidFd(tgid as u64));
            // N2.6b: Reclaim all interval timers and POSIX timers owned by this process.
            crate::time::cleanup_all_timers_for_process(tgid);
            // N2.5: Clear unreported stop/continue events and release console ctty
            // if the exiting process was the controlling session leader.
            own_group.clear_job_wait_events();
            if tgid == own_group.sid() {
                console_tty_release_session(tgid);
            }
            if tgid == pid {
                handle_namespace_init_death(pid, &pid_ns_chain);
            } else {
                handle_namespace_init_death(tgid, &leader_chain);
            }
        }

        // 将孤儿进程重新分配给 init 进程 (PID 1)
        // R171-S-R170-5-01 FIX (SLICE 3): pass `pid` (the dying process) so
        // reparent_orphans excludes it as a reaper candidate (it has already
        // drained its own children list above).
        //
        // F15: reparent before the namespace detach below. Until then a child's
        // ppid names this pid, and once the pid has no namespace mapping the
        // child's getppid() translates it to 0, which another CPU could observe
        // (Linux reparents in exit_notify, long before the pid is released).
        // The init-death cascade above has already marked a dying namespace as
        // shutting down, so reaper selection is unchanged.
        if !children_to_reparent.is_empty() {
            reparent_orphans(&children_to_reparent, pid, &own_group);
        }
        // Wave 4: Detach any tracees owned by this exiting tracer (gated on the
        // task-local attachment count so unrelated exiting processes never scan
        // `PROCESS_TABLE`).
        if had_ptrace_attachments {
            detach_ptrace_tracees_on_tracer_exit(pid, generation);
        }
        if !dropped_ptrace_reports.is_empty() {
            for rep in dropped_ptrace_reports.iter() {
                dec_active_ptrace_count();
                release_ptrace_exit_reservation(rep.global_pid, rep.tracee_generation);
            }
        }
        drop(dropped_ptrace_reports);

        // F.1: Detach from all namespaces
        crate::pid_namespace::detach_pid_chain(&pid_ns_chain, pid);
        if !leader_chain.is_empty() {
            crate::pid_namespace::detach_pid_chain(&leader_chain, tgid);
        }
        drop(leader_chain);

        // 处理 clear_child_tid (CLONE_CHILD_CLEARTID)
        // 线程退出时将 clear_child_tid 地址处的值设为 0 并唤醒 futex
        //
        // GAP-5 slice 4 G3: no mmap-region gate. The RF184-1 gate accepted only
        // words inside `mmap_regions`, but the tid word usually lives in `.bss`,
        // `.data` or on a stack, so most exits skipped both the clear and the
        // wake and a joiner waited forever. The write needs no such gate:
        // - it runs under this task's own root (CR3 switched below), and
        //   the usercopy helper validates the user range (MMAP_MIN_ADDR up to
        //   the user top) before touching it;
        // - a fault fails the copy through the exception table. A COW word is
        //   resolved in the active (this task's) page table. Shared-anonymous
        //   resolution declines when the active root is not the current
        //   task's own (`handle_shared_page_fault`), because this path may run
        //   for a task that is not current (deferred IRQ kill drain);
        // - a concurrent munmap/mmap by a CLONE_VM sibling can only redirect the
        //   write within that same address space, as on Linux.
        // The futex wake runs only after the write succeeded.
        //
        // C3 (#90): an aligned clear is one 32-bit store. A
        // sibling that loads the word while it is cleared byte by byte can see
        // its own TID in it.
        if clear_child_tid != 0 && memory_space != 0 {
            let tid_addr = clear_child_tid as usize;

            // R24-3 fix: 写入 0 到 clear_child_tid 地址（SMAP + fault-tolerant）
            // 注意：需要在正确的地址空间中执行
            let cleared = unsafe {
                use x86_64::structures::paging::PhysFrame;
                use x86_64::PhysAddr;

                let target = PhysAddr::try_new(memory_space as u64)
                    .ok()
                    .filter(|_| memory_space & 0xfff == 0)
                    .map(PhysFrame::containing_address);
                target.is_some_and(|target| {
                    mm::tlb_shootdown::with_temporary_address_space(target, || {
                        store_user_tid_word(tid_addr, 0).is_ok()
                    })
                })
            };

            if cleared {
                // 唤醒等待在 clear_child_tid 地址上的 futex
                let woken = notify_futex_wake(tgid, tid_addr, 1);
                if woken > 0 {
                    // R102-L6 FIX: Gate address-revealing log behind debug_assertions
                    kprintln!(
                        "  Woke {} waiters on clear_child_tid=0x{:x}",
                        woken,
                        clear_child_tid
                    );
                    let _ = woken; // suppress unused warning in release
                }
            } else {
                // A misaligned word can fault after a partial byte copy.
                #[cfg(debug_assertions)]
                kprintln!(
                    "[terminate_process] clear_child_tid write to 0x{:x} failed; no wake",
                    clear_child_tid
                );
            }
        }

        // N4: If this exiting task is a `CLONE_VFORK` child that never called
        // `execve`, switch off the shared CR3 (when self-exiting) and detach its
        // shared `memory_space`/`mm` BEFORE marking `teardown_done` and waking
        // the suspended parent. The zombie remains waitable with its exit code,
        // while the parent is immediately free to `execve()` or exit cleanly.
        if vfork_parent.is_some() {
            if current_pid() == Some(pid) {
                activate_memory_space(0, Some(0));
            }
            let _ = detach_vfork_child_shared_vm(pid, &process);
        }

        // Capture stable real UID outside PCB lock if a sibling held the
        // credentials write lock during teardown so `waitid` `si_uid` never
        // permanently records the 65534 LSM fallback.
        let final_exit_uid = if let Some(uid) = captured_exit_uid {
            uid
        } else if let Some(creds_arc) = creds_for_exit_uid.take() {
            creds_arc.credentials.read().uid
        } else {
            lsm_uid
        };

        // Balance per-tracer attachment reservation for BOTH natural-parent-group
        // and non-child tracees, and publish a separate `PtraceExitReport` ONLY
        // when the tracer belongs to a DIFFERENT thread group than the natural
        // parent (preventing duplicate wait reports when a sibling thread of the
        // parent traces the child). Store host KUID (`host_uid`) so `waitid` can
        // translate `si_uid` into the waiting tracer's user namespace.
        let mut notify_nonchild_tracer: Option<(ProcessId, ProcessId, u32, i32, i32)> = None;
        let mut reserved_for_nonchild_tracer = false;
        if let Some((tpid, tgen, child_pgid, child_exit_pid_identity, tracee_user_ns, term_sig)) =
            detached_tracer
        {
            let parent_tgid = get_process(parent_pid)
                .map(|p| p.lock().tgid)
                .unwrap_or(parent_pid);
            let host_uid = tracee_user_ns.map_uid_from_ns(final_exit_uid);
            let mut stored = false;
            if let Some(tracer_arc) = get_process(tpid) {
                let mut tracer = tracer_arc.lock();
                if tracer.generation == tgen
                    && !matches!(
                        tracer.state,
                        ProcessState::Zombie | ProcessState::Terminated
                    )
                {
                    tracer.ptrace_attached_count = tracer.ptrace_attached_count.saturating_sub(1);
                    let is_other_thread_group = tracer.tgid != parent_tgid;
                    if is_other_thread_group {
                        let tracer_ns =
                            crate::pid_namespace::owning_namespace(&tracer.pid_ns_chain)
                                .unwrap_or_else(|| {
                                    Arc::clone(&crate::pid_namespace::ROOT_PID_NAMESPACE)
                                });
                        let view_pid = child_exit_pid_identity
                            .pid_in(tracer_ns.id().raw())
                            .unwrap_or(pid);
                        let view_uid = host_uid
                            .and_then(|kuid| tracer.user_ns.map_uid_to_ns(kuid))
                            .unwrap_or(65534);
                        let (cld_code, cld_status) = if term_sig != 0 {
                            (2i32, term_sig as i32) // CLD_KILLED
                        } else {
                            (1i32, exit_code & 0xff) // CLD_EXITED
                        };
                        let report = PtraceExitReport {
                            global_pid: pid,
                            tracee_generation: generation,
                            view_pid,
                            pgid: child_pgid,
                            exit_code,
                            term_sig,
                            host_uid,
                            claimed: false,
                        };
                        if tracer.ptrace_exit_reports.try_push(report).is_ok() {
                            stored = true;
                            notify_nonchild_tracer =
                                Some((tpid, view_pid, view_uid, cld_code, cld_status));
                        }
                    }
                }
            }
            if stored {
                reserved_for_nonchild_tracer = true;
            } else {
                dec_active_ptrace_count();
            }
        }

        // R169-9 FIX: heavy teardown (cgroup detach / pid-ns detach / clear_child_tid
        // futex / FPU-owner clear / watchdog / reparent) is now COMPLETE. Publish
        // teardown completion (Release) BEFORE waking/notifying the parent, so the
        // woken waiter (and any concurrent reaper) observes `teardown_done == true`
        // together with the already-set `Zombie` state and may now reap. Until this
        // store, every reaper gate (wait_process / cleanup_zombie / sys_wait4) sees
        // `teardown_done == false` and refuses to free the PCB — closing the
        // IRQ-deferred early-reap / teardown-bypass leak (R169-9 BREAK #1).
        let (group, self_exit_on_cpu, still_reserved_for_tracer) = {
            let mut proc = process.lock();
            proc.exit_uid = final_exit_uid;
            proc.ptrace_exit_tracer = None;
            if !reserved_for_nonchild_tracer {
                proc.ptrace_exit_pending_reap = false;
            }
            let still_reserved = proc.ptrace_exit_pending_reap;
            proc.teardown_done.store(true, Ordering::Release);
            let self_exit_on_cpu =
                current_pid() == Some(pid) && proc.on_cpu.load(Ordering::Acquire);
            (
                Arc::clone(&proc.thread_group),
                self_exit_on_cpu,
                still_reserved,
            )
        };

        if let Some((tpid, view_pid, view_uid, cld_code, cld_status)) = notify_nonchild_tracer {
            notify_tracer_of_ptrace_event_with_info(
                tpid, pid, view_pid, view_uid, cld_code, cld_status,
            );
        }

        // N4: Release a parent blocked in `sys_clone(CLONE_VFORK)` once this
        // child has completed teardown and will never touch the shared VM again.
        if let Some(vp) = vfork_parent {
            wake_vfork_parent(vp, pid);
        }

        if tgid == pid {
            // GAP-5 slice 4 G1: a group is reported once, when its last member
            // is gone. Decided under PROCESS_TABLE after the teardown_done store
            // above; `cleanup_zombie` of the last non-leader decides the other
            // order under the same lock, and the claim makes it exactly once.
            // A single-task process is its own last member and is reported here,
            // as before (R160-16 SIGCHLD plus the parent wake).
            // Wave 4: if a non-child tracer still holds an unconsumed exit report,
            // defer notifying the natural parent until the tracer reaps or exits.
            let report = if still_reserved_for_tracer {
                false
            } else {
                let _table = PROCESS_TABLE.read();
                group.members() == 1 && group.claim_parent_notification()
            };
            if report {
                notify_parent_of_group_exit(parent_pid, pid, &group, self_exit_on_cpu);
            }
        } else {
            // A non-leader thread has no parent to report to; the deferred
            // drain reaps it once it has switched out.
            mark_thread_autoreap(pid);
        }
        // KSA-011: `group` and the other locals drop before the caller's
        // terminal switch abandons this stack.
        drop(group);
        teardown_completed = true;
    }
    // EXT-CI: emit only after synchronous teardown, parent notification and
    // local guard/Arc drops. This is not a scheduler-retirement or global
    // quiescence claim; the host retains a tail window and final diagnostics.
    if pid == 1 {
        // Flush any buffered filesystem writes (e.g. ext2 writeback cache)
        // before emitting CI-EXIT so clean guest shutdown persists all writes
        // to durable media before the host terminates QEMU or inspects disk.
        crate::syscall::invoke_vfs_shutdown_sync();
        if teardown_completed {
            klog_always!("CI-EXIT pid=1 code={} stage=teardown-complete", exit_code);
        }
        // Drain any IRQ-buffered serial output synchronously before PID 1
        // retires so exit markers and TD-SERIAL-1 diagnostics are never lost.
        drivers::vga_buffer::flush_serial_sync();
    }
}

/// GAP-5 slice 4 G1: with `PROCESS_TABLE` held and the group's last non-leader
/// just removed, claim the single report of the group's exit if the leader is a
/// torn-down zombie of the same group. Returns the leader's parent.
fn claim_group_exit_report_locked(
    table: &AdmittedVec<Option<ProcessArc>>,
    leader_pid: ProcessId,
    group: &Arc<ThreadGroup>,
) -> Option<ProcessId> {
    let leader = table.get(leader_pid)?.as_ref()?;
    let leader = leader.lock();
    let reportable = Arc::ptr_eq(&leader.thread_group, group)
        && leader.state == ProcessState::Zombie
        && !leader.ptrace_exit_pending_reap
        && leader.teardown_done.load(Ordering::Acquire);
    (reportable && group.claim_parent_notification()).then_some(leader.ppid)
}

/// Wave 4: Release a zombie leader's non-child tracer reservation once the
/// tracer consumes its `PtraceExitReport` or exits, then notify and wake the
/// tracee's natural parent (or current reaper after reparenting) if teardown is
/// complete and this leader is the last remaining group member.
pub(crate) fn release_ptrace_exit_reservation(child_pid: ProcessId, child_gen: u64) {
    let notify = {
        let Some(child_arc) = get_process(child_pid) else {
            return;
        };
        let mut child = child_arc.lock();
        if child.generation != child_gen || !child.ptrace_exit_pending_reap {
            return;
        }
        child.ptrace_exit_pending_reap = false;
        let ready = child.state == ProcessState::Zombie
            && child.tgid == child_pid
            && child.teardown_done.load(Ordering::Acquire);
        if ready {
            Some((child.ppid, Arc::clone(&child.thread_group)))
        } else {
            None
        }
    };
    if let Some((parent_pid, group)) = notify {
        let should_notify = {
            let _table = PROCESS_TABLE.read();
            group.members() == 1 && group.claim_parent_notification()
        };
        if should_notify {
            notify_parent_of_group_exit(parent_pid, child_pid, &group, false);
        }
    }
}

/// GAP-5 slice 4 G1: report a group's exit to its parent (R160-16 SIGCHLD)
/// and wake it if it waits for any child or for `leader_pid`. Process context,
/// no lock held. KSA-011: only requests a reschedule, never switches here.
///
/// GAP-5 G8 (review D2): `reported_parent` was read when the report was
/// claimed; the parent may have exited since and handed the zombie leader on.
/// The leader's current parent is read under PROCESS_TABLE, where reparenting
/// runs; that parent's thread group (whose members may wait for it; immutable)
/// is read after the table is released. `reported_parent` is used only when
/// the leader is already gone.
/// Wake `parent_proc` for an exiting child and advance `child_events` while
/// holding the parent PCB lock whenever this non-terminated parent is the sole
/// table member of its thread group.
fn notify_parent_pcb_for_child_exit(
    parent_proc: &mut Process,
    leader_pid: ProcessId,
    now_tick: u64,
    self_exit_on_cpu: bool,
) -> (bool, Arc<ThreadGroup>, bool) {
    let group = Arc::clone(&parent_proc.thread_group);
    let single = parent_proc.state != ProcessState::Terminated && group.members() <= 1;
    if single {
        // lint-fetch-add: allow (a change counter, compared only for inequality)
        group.child_events.fetch_add(1, Ordering::SeqCst);
    }
    let woke = if should_defer_parent_reap_wake(self_exit_on_cpu, single) {
        false
    } else {
        parent_proc.wake_for_child_exit(leader_pid, now_tick)
    };
    (woke, group, single)
}

/// Complete a group exit notification for a single- or multi-threaded parent.
fn notify_parent_of_group_exit(
    reported_parent: ProcessId,
    leader_pid: ProcessId,
    leader_group: &Arc<ThreadGroup>,
    self_exit_on_cpu: bool,
) {
    let (parent_pid, parent_arc) = {
        let table = PROCESS_TABLE.lock();
        let current = table
            .get(leader_pid)
            .and_then(Option::as_ref)
            .and_then(|leader| {
                let leader = leader.lock();
                Arc::ptr_eq(&leader.thread_group, leader_group).then_some(leader.ppid)
            });
        let parent_pid = current.unwrap_or(reported_parent);
        let parent_arc = table
            .get(parent_pid)
            .and_then(Option::as_ref)
            .map(Arc::clone);
        (parent_pid, parent_arc)
    };
    if parent_pid == 0 {
        return;
    }
    let _ = crate::signal::send_signal_kernel(parent_pid, crate::signal::Signal::SIGCHLD);

    // Lock the parent PCB once (reusing `parent_arc` fetched above). If this
    // non-terminated parent is the sole table member of its thread group,
    // increment `child_events` BEFORE waking while holding the PCB lock so a
    // concurrent `wait_reap_group` cannot observe the old counter and sleep
    // after `wake_for_child_exit` ran; then skip the O(PROCESS_TABLE) scan.
    let (mut wake_parent, parent_group, single_member) = if let Some(parent) = parent_arc {
        let mut parent_proc = parent.lock();
        let (woke, group, single) = notify_parent_pcb_for_child_exit(
            &mut parent_proc,
            leader_pid,
            crate::get_ticks(),
            self_exit_on_cpu,
        );
        (woke, Some(group), single)
    } else {
        (false, None, false)
    };
    // GAP-5 G8 (review D3): any member of the parent's group may wait for it.
    if let Some(group) = parent_group {
        if !single_member {
            wake_parent |= wake_group_child_waiters(&group, leader_pid);
        }
    }
    if wake_parent {
        let _ = crate::signal::kernel_kick_published();
    }
}

static DETACHED_ZOMBIE_MM: spin::Once<Arc<OwnerCpuMutex<MmState>>> = spin::Once::new();

fn detached_zombie_mm() -> Option<Arc<OwnerCpuMutex<MmState>>> {
    if let Some(mm) = DETACHED_ZOMBIE_MM.get() {
        return Some(Arc::clone(mm));
    }
    let fresh = Arc::try_new(OwnerCpuMutex::new(MmState::new(DEFAULT_MMAP_BASE))).ok()?;
    Some(Arc::clone(DETACHED_ZOMBIE_MM.call_once(|| fresh)))
}

/// N4: Atomically swap `proc.memory_space`/`user_memory_space` (and optionally
/// detach a shared `CLONE_VFORK | CLONE_VM` `MmState` onto `detached_mm`) under
/// `PROCESS_TABLE.lock()` in canonical `PROCESS_TABLE -> PCB` order, and decide
/// single-owner final teardown ownership of `old_space`.
///
/// Linearizes strictly against `cleanup_zombie()` and `detach_vfork_child_shared_vm()`
/// (all three take `PROCESS_TABLE.lock()`), so `old_space` is freed by the sole
/// last owner — never double-freed and never leaked.
pub(crate) fn commit_exec_memory_space_swap(
    pid: ProcessId,
    process: &ProcessArc,
    new_memory_space: usize,
    new_user_memory_space: usize,
    detached_mm: Option<(Arc<OwnerCpuMutex<MmState>>, HeapReservation)>,
) -> (usize, usize, bool, Option<Arc<OwnerCpuMutex<MmState>>>) {
    let table = PROCESS_TABLE.lock();
    let (old_space, old_user_space, displaced_old_mm) = {
        let mut proc = process.lock();
        let old_space = proc.memory_space;
        let old_user_space = proc.user_memory_space;
        proc.memory_space = new_memory_space;
        proc.user_memory_space = new_user_memory_space;
        let displaced = detached_mm.map(|(new_mm, res)| proc.commit_detached_mm(new_mm, res));
        (old_space, old_user_space, displaced)
    };
    let still_shared = old_space != 0
        && table.iter().enumerate().any(|(idx, slot)| {
            if idx == pid {
                return false;
            }
            slot.as_ref().is_some_and(|other_arc| {
                let other = other_arc.lock();
                other.memory_space == old_space && other.state != ProcessState::Terminated
            })
        });
    let owns_old_space = old_space != 0 && !still_shared;
    // When another non-Terminated task still references `old_space`, it also
    // holds a live `Arc` to `displaced_old_mm`. Dropping our clone before
    // releasing `PROCESS_TABLE` is a pure atomic decrement (never frees
    // `MmState`) and guarantees a subsequent `cleanup_zombie` on that surviving
    // owner observes `Arc::strong_count(&mm) == 1`.
    let returned_old_mm = if owns_old_space {
        displaced_old_mm
    } else {
        drop(displaced_old_mm);
        None
    };
    drop(table);
    (old_space, old_user_space, owns_old_space, returned_old_mm)
}

/// N4: Detach an exiting `CLONE_VFORK | CLONE_VM` child from its shared address
/// space and shared `MmState` under `PROCESS_TABLE.lock()` BEFORE waking the
/// suspended vfork parent, while keeping the zombie waitable in `PROCESS_TABLE`.
///
/// Only detaches when at least one other non-Terminated task still references
/// `memory_space`. If this child is the sole remaining owner (e.g. parent died
/// and was reaped first), it retains `memory_space` and `mm` so `cleanup_zombie`
/// performs the final cgroup uncharge and page-table release.
pub(crate) fn detach_vfork_child_shared_vm(pid: ProcessId, process: &ProcessArc) -> bool {
    detach_vfork_child_shared_vm_with_replacement(pid, process, detached_zombie_mm())
}

fn detach_vfork_child_shared_vm_with_replacement(
    pid: ProcessId,
    process: &ProcessArc,
    replacement_mm: Option<Arc<OwnerCpuMutex<MmState>>>,
) -> bool {
    // Fail closed without clearing `memory_space` if no replacement `MmState`
    // is available: page-table ownership and `MmState` ownership must remain
    // coupled so parent-first reaping preserves `keep_address_space == true`
    // and the child's later cleanup owns both page-table and cgroup teardown.
    let Some(replacement_mm) = replacement_mm else {
        return false;
    };
    let table = PROCESS_TABLE.lock();
    let ms = {
        let proc = process.lock();
        proc.memory_space
    };
    if ms == 0 {
        return false;
    }
    let still_shared = table.iter().enumerate().any(|(idx, slot)| {
        if idx == pid {
            return false;
        }
        slot.as_ref().is_some_and(|other_arc| {
            let other = other_arc.lock();
            other.memory_space == ms && other.state != ProcessState::Terminated
        })
    });
    if !still_shared {
        return false;
    }
    let displaced_mm = {
        let mut proc = process.lock();
        if proc.memory_space != ms {
            return false;
        }
        proc.memory_space = 0;
        proc.user_memory_space = 0;
        core::mem::replace(&mut proc.mm, replacement_mm)
    };
    // Safe under `PROCESS_TABLE.lock()`: `still_shared == true` proves another
    // live/zombie task in `table` holds a strong reference to the shared `MmState`,
    // so dropping `displaced_mm` only decrements the atomic refcount.
    drop(displaced_mm);
    drop(table);
    true
}

/// N4: Wake a parent blocked in `sys_clone(CLONE_VFORK)` once `child_pid` has
/// detached its address space via `execve` or completed exit teardown.
/// Call with NO process lock held.
pub fn wake_vfork_parent(vfork_parent_pid: ProcessId, child_pid: ProcessId) {
    let Some(parent) = get_process(vfork_parent_pid) else {
        return;
    };
    let woke = {
        let mut parent_proc = parent.lock();
        parent_proc.wake_for_vfork_done(child_pid, crate::get_ticks())
    };
    if woke {
        let _ = crate::signal::kernel_kick_published();
    }
}

// ============================================================================
// N2.5: Console Controlling Terminal State & Parent Job-Control Notification
// ============================================================================

/// Console controlling terminal ownership (`TIOCSCTTY`/`TIOCGPGRP`/`TIOCSPGRP`/`TIOCNOTTY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConsoleTtyState {
    /// Owning session leader global PID (`None` if detached).
    pub(crate) session_sid: Option<ProcessId>,
    /// Current foreground process group global PGID (`0` if none).
    pub(crate) fg_pgid: ProcessId,
}

impl ConsoleTtyState {
    const fn new() -> Self {
        Self {
            session_sid: None,
            fg_pgid: 0,
        }
    }
}

static CONSOLE_TTY: Mutex<ConsoleTtyState> = Mutex::new(ConsoleTtyState::new());
/// Lock-free mirror of `CONSOLE_TTY.session_sid` (`0` = `None`) so routine
/// process exits avoid acquiring the global `CONSOLE_TTY` spinlock.
static CONSOLE_TTY_SESSION_SID: AtomicUsize = AtomicUsize::new(0);

/// Seed PID 1's initial session as the default console controlling terminal if
/// no session owns it yet.
pub(crate) fn console_tty_init_root_session(sid: ProcessId) {
    let mut tty = CONSOLE_TTY.lock();
    if tty.session_sid.is_none() {
        tty.session_sid = Some(sid);
        tty.fg_pgid = sid;
        CONSOLE_TTY_SESSION_SID.store(sid, Ordering::Release);
    }
}

/// Release the console controlling terminal when its owning session leader exits.
pub(crate) fn console_tty_release_session(sid: ProcessId) -> Option<ProcessId> {
    if CONSOLE_TTY_SESSION_SID.load(Ordering::Acquire) != sid {
        return None;
    }
    let mut tty = CONSOLE_TTY.lock();
    if tty.session_sid == Some(sid) {
        let old_fg = tty.fg_pgid;
        tty.session_sid = None;
        tty.fg_pgid = 0;
        CONSOLE_TTY_SESSION_SID.store(0, Ordering::Release);
        return (old_fg != 0).then_some(old_fg);
    }
    None
}

/// Pure `TIOCSCTTY` transition helper.
pub(crate) fn console_tty_attach(
    sid: ProcessId,
    pgid: ProcessId,
    steal: bool,
    is_privileged: bool,
) -> Result<(), crate::syscall::SyscallError> {
    let mut tty = CONSOLE_TTY.lock();
    match tty.session_sid {
        None => {
            tty.session_sid = Some(sid);
            tty.fg_pgid = pgid;
            CONSOLE_TTY_SESSION_SID.store(sid, Ordering::Release);
            Ok(())
        }
        Some(owner) if owner == sid => Ok(()),
        Some(_) if steal && is_privileged => {
            tty.session_sid = Some(sid);
            tty.fg_pgid = pgid;
            CONSOLE_TTY_SESSION_SID.store(sid, Ordering::Release);
            Ok(())
        }
        Some(_) => Err(crate::syscall::SyscallError::EPERM),
    }
}

/// Query foreground PGID for a caller attached to the console controlling terminal.
pub(crate) fn console_tty_get_fg_pgid(
    caller_sid: ProcessId,
    has_ctty: bool,
) -> Result<ProcessId, crate::syscall::SyscallError> {
    if !has_ctty {
        return Err(crate::syscall::SyscallError::ENOTTY);
    }
    let tty = CONSOLE_TTY.lock();
    if tty.session_sid != Some(caller_sid) {
        return Err(crate::syscall::SyscallError::ENOTTY);
    }
    Ok(tty.fg_pgid)
}

/// Update foreground PGID for a caller attached to the console controlling terminal.
pub(crate) fn console_tty_set_fg_pgid(
    caller_sid: ProcessId,
    has_ctty: bool,
    new_fg_pgid: ProcessId,
) -> Result<(), crate::syscall::SyscallError> {
    if !has_ctty {
        return Err(crate::syscall::SyscallError::ENOTTY);
    }
    let mut tty = CONSOLE_TTY.lock();
    if tty.session_sid != Some(caller_sid) {
        return Err(crate::syscall::SyscallError::ENOTTY);
    }
    tty.fg_pgid = new_fg_pgid;
    Ok(())
}

/// Query owning session ID for a caller attached to the console controlling terminal.
pub(crate) fn console_tty_get_sid(
    caller_sid: ProcessId,
    has_ctty: bool,
) -> Result<ProcessId, crate::syscall::SyscallError> {
    if !has_ctty {
        return Err(crate::syscall::SyscallError::ENOTTY);
    }
    let tty = CONSOLE_TTY.lock();
    if tty.session_sid != Some(caller_sid) {
        return Err(crate::syscall::SyscallError::ENOTTY);
    }
    Ok(caller_sid)
}

/// Check whether at least one live (non-zombie, non-terminated) process in
/// session `sid` currently belongs to process group `pgid`.
pub(crate) fn pgid_exists_in_session(pgid: ProcessId, sid: ProcessId) -> bool {
    let table = PROCESS_TABLE.lock();
    for slot in table.iter() {
        let Some(arc) = slot else { continue };
        let proc = arc.lock();
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
            continue;
        }
        if proc.thread_group.sid() == sid && proc.thread_group.pgid() == pgid {
            return true;
        }
    }
    false
}

/// N2.5: Notify the parent of `child_pid` that the child stopped (`stopped == true`)
/// or continued (`stopped == false`).
///
/// Honors `SA_NOCLDSTOP` on the parent's `SIGCHLD` disposition (suppresses the
/// `SIGCHLD` signal itself while still advancing `child_events` and waking any
/// parent blocked in `wait4`/`waitid` with `WUNTRACED`/`WCONTINUED`).
pub(crate) fn notify_parent_of_job_control_event(child_pid: ProcessId, _stopped: bool) {
    let (leader_pid, parent_pid, parent_arc) = {
        let table = PROCESS_TABLE.lock();
        let Some(child_arc) = table.get(child_pid).and_then(Option::as_ref) else {
            return;
        };
        let (tgid, mut ppid) = {
            let child = child_arc.lock();
            (child.tgid, child.ppid)
        };
        // Nonleader CLONE_THREAD tasks keep `ppid == 0`; resolve the thread
        // group's natural parent via the group leader so group stops initiated
        // by any traced member still send SIGCHLD and wake wait4(WUNTRACED).
        if ppid == 0 && tgid != child_pid {
            if let Some(leader_arc) = table.get(tgid).and_then(Option::as_ref) {
                ppid = leader_arc.lock().ppid;
            }
        }
        if ppid == 0 {
            return;
        }
        let parent_arc = table.get(ppid).and_then(Option::as_ref).map(Arc::clone);
        (tgid, ppid, parent_arc)
    };

    let send_sigchld = parent_arc.as_ref().is_some_and(|p| {
        let sigactions = Arc::clone(&p.lock().sigactions);
        let chld = sigactions.get((crate::signal::Signal::SIGCHLD.as_u8() - 1) as usize);
        (chld.flags & crate::signal::SA_NOCLDSTOP) == 0
    });
    if send_sigchld {
        let _ = crate::signal::send_signal_kernel(parent_pid, crate::signal::Signal::SIGCHLD);
    }

    let (mut wake_parent, parent_group, single_member) = if let Some(parent) = parent_arc {
        let mut parent_proc = parent.lock();
        let (woke, group, single) = notify_parent_pcb_for_child_exit(
            &mut parent_proc,
            leader_pid,
            crate::get_ticks(),
            false,
        );
        (woke, Some(group), single)
    } else {
        (false, None, false)
    };
    if let Some(group) = parent_group {
        if !single_member {
            wake_parent |= wake_group_child_waiters(&group, leader_pid);
        }
    }
    if wake_parent {
        let _ = crate::signal::kernel_kick_published();
    }
}

/// Wave 4: Global count of currently attached ptrace relationships.
/// Fast-path guard so `terminate_process()` and `wait4()` incur zero overhead
/// when no process is being traced.
static ACTIVE_PTRACE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Global count of tasks carrying a divergent `PtraceRipRflags::Syscall`
/// overlay requiring an `IRETQ` syscall exit so normal syscalls pay a single
/// atomic load and untaken branch.
static PENDING_SYSCALL_IRETQ_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub fn has_pending_syscall_iretq() -> bool {
    PENDING_SYSCALL_IRETQ_COUNT.load(Ordering::Acquire) != 0
}

#[inline]
fn inc_pending_syscall_iretq() {
    let _ = PENDING_SYSCALL_IRETQ_COUNT
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1));
}

#[inline]
fn dec_pending_syscall_iretq() {
    let _ = PENDING_SYSCALL_IRETQ_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
        Some(n.saturating_sub(1))
    });
}

/// Independent `(rip, rflags)` overlay separated from `SyscallFrame.{rcx, r11}`.
///
/// `Drop` automatically maintains `PENDING_SYSCALL_IRETQ_COUNT` so a `Syscall`
/// overlay can never leak its fast-path guard across exit, recycle, or teardown.
#[derive(Debug, PartialEq, Eq)]
pub enum PtraceRipRflags {
    None,
    /// Parked at a Ring-3 `#DB`/`#BP`/IRQ stop whose hardware `IRETQ` frame
    /// owns `(rip, rflags)` separately from `SyscallFrame.{rcx, r11}`.
    Irq {
        rip: u64,
        rflags: u64,
    },
    /// Inside a syscall where `RCX`/`R11` diverged from `RIP`/`RFLAGS` (e.g.,
    /// via `PTRACE_POKEUSER`/`PTRACE_SETREGS` or `rt_sigreturn`); carries the
    /// task-owned kernel-stack `SyscallFrame` pointer across any voluntary or
    /// preemptive reschedule so syscall exit can return via `IRETQ` instead of
    /// `SYSRETQ` and restore all four values.
    Syscall {
        rip: u64,
        rflags: u64,
        frame_ptr: u64,
    },
}

impl PtraceRipRflags {
    #[inline]
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    pub fn is_irq(&self) -> bool {
        matches!(self, Self::Irq { .. })
    }

    #[inline]
    pub fn is_syscall(&self) -> bool {
        matches!(self, Self::Syscall { .. })
    }

    #[inline]
    pub fn rip_rflags(&self) -> Option<(u64, u64)> {
        match *self {
            Self::None => None,
            Self::Irq { rip, rflags } | Self::Syscall { rip, rflags, .. } => Some((rip, rflags)),
        }
    }

    #[inline]
    pub fn rip_rflags_mut(&mut self) -> Option<(&mut u64, &mut u64)> {
        match self {
            Self::None => None,
            Self::Irq { rip, rflags } | Self::Syscall { rip, rflags, .. } => Some((rip, rflags)),
        }
    }

    #[inline]
    pub fn set_irq(&mut self, rip: u64, rflags: u64) {
        *self = Self::Irq { rip, rflags };
    }

    #[inline]
    pub fn set_syscall(&mut self, new_rip: u64, new_rflags: u64, new_frame_ptr: u64) {
        match self {
            Self::Syscall {
                rip,
                rflags,
                frame_ptr,
            } => {
                *rip = new_rip;
                *rflags = new_rflags;
                *frame_ptr = new_frame_ptr;
            }
            _ => {
                inc_pending_syscall_iretq();
                *self = Self::Syscall {
                    rip: new_rip,
                    rflags: new_rflags,
                    frame_ptr: new_frame_ptr,
                };
            }
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        *self = Self::None;
    }

    #[inline]
    pub fn clear_irq_only(&mut self) {
        if matches!(self, Self::Irq { .. }) {
            *self = Self::None;
        }
    }

    #[inline]
    pub fn take_irq(&mut self) -> Option<(u64, u64)> {
        if matches!(self, Self::Irq { .. }) {
            match core::mem::replace(self, Self::None) {
                Self::Irq { rip, rflags } => Some((rip, rflags)),
                _ => None,
            }
        } else {
            None
        }
    }

    #[inline]
    pub fn take_syscall(&mut self) -> Option<(u64, u64, u64)> {
        if matches!(self, Self::Syscall { .. }) {
            match core::mem::replace(self, Self::None) {
                Self::Syscall {
                    rip,
                    rflags,
                    frame_ptr,
                } => Some((rip, rflags, frame_ptr)),
                _ => None,
            }
        } else {
            None
        }
    }
}

impl Drop for PtraceRipRflags {
    fn drop(&mut self) {
        if matches!(self, Self::Syscall { .. }) {
            dec_pending_syscall_iretq();
        }
    }
}

/// Global count of tasks carrying a preserved `PTRACE_INTERRUPT` relative-wait
/// restart deadline so normal timed syscalls take zero locks.
static ACTIVE_PTRACE_RESTART_DEADLINES: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(crate) fn active_ptrace_restart_deadlines() -> usize {
    ACTIVE_PTRACE_RESTART_DEADLINES.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn inc_active_ptrace_restart_deadlines() {
    // lint-fetch-add: allow (bounded by active tasks <= MAX_PROCESSES)
    ACTIVE_PTRACE_RESTART_DEADLINES.fetch_add(1, Ordering::AcqRel);
    bump_syscall_slow_event_seq();
}

#[inline]
pub(crate) fn dec_active_ptrace_restart_deadlines() {
    let _ =
        ACTIVE_PTRACE_RESTART_DEADLINES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.saturating_sub(1))
        });
}

/// Queue a ptrace group-stop notification when a traced task enters job-control
/// stop so `wait_for_job_control_resume` notifies the tracer (with
/// `PTRACE_EVENT_STOP` + `PTRACE_LISTEN` support for `PTRACE_SEIZE` tracers, or
/// a plain signal stop for legacy `PTRACE_ATTACH`/`PTRACE_TRACEME` tracers).
pub(crate) fn queue_seized_group_stop_locked(proc: &mut Process, sig: u8) {
    if proc.tracer_pid.is_some() && !proc.ptrace_stopped {
        if proc.ptrace_seized {
            let ev: u8 = 128; // PTRACE_EVENT_STOP
            let self_ns_pid = crate::pid_namespace::pid_in_owning_namespace(&proc.pid_ns_chain)
                .unwrap_or(proc.pid);
            let (ruid, uid_pending) = match proc.shared_credentials().try_read() {
                Some(c) => (c.uid, false),
                None => (65534, true),
            };
            proc.ptrace_siginfo = crate::syscall::make_ptrace_siginfo_with_code(
                sig,
                ((ev as i32) << 8) | (sig as i32),
                self_ns_pid,
                ruid,
            );
            proc.ptrace_siginfo_valid = true;
            proc.ptrace_siginfo_uid_pending = uid_pending;
            proc.ptrace_request_stop_sig = sig;
            proc.ptrace_stop_event_code = ev;
            proc.ptrace_in_group_stop = true;
            proc.ptrace_listening = false;
            proc.ptrace_group_stop_sig = sig;
        } else {
            // Legacy `PTRACE_ATTACH`/`PTRACE_TRACEME` group-stop: report the
            // stopping signal with no `PTRACE_EVENT_STOP` code and mark siginfo
            // unavailable so `PTRACE_GETSIGINFO` returns `EINVAL` per Linux
            // `ptrace(2)`.
            proc.ptrace_siginfo = [0u8; 128];
            proc.ptrace_siginfo_valid = false;
            proc.ptrace_siginfo_uid_pending = false;
            proc.ptrace_request_stop_sig = sig;
            proc.ptrace_stop_event_code = 0;
            proc.ptrace_in_group_stop = false;
            proc.ptrace_listening = false;
            proc.ptrace_group_stop_sig = sig;
        }
    }
}

/// `PTRACE_O_EXITKILL` option bit (Linux UAPI `1 << 20`).
pub const PTRACE_O_EXITKILL_BIT: u32 = 0x0010_0000;

#[inline]
pub fn active_ptrace_count() -> usize {
    ACTIVE_PTRACE_COUNT.load(Ordering::Acquire)
}

#[inline]
pub(crate) fn inc_active_ptrace_count() {
    let _ =
        ACTIVE_PTRACE_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_add(1));
}

#[inline]
pub(crate) fn dec_active_ptrace_count() {
    let _ = ACTIVE_PTRACE_COUNT.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
        Some(n.saturating_sub(1))
    });
}

/// Wake a tracer waiting in `wait4`/`waitid` and send `SIGCHLD` with Linux
/// `_sigchld` `siginfo_t` (`CLD_TRAPPED`, translated tracee PID/UID, stop
/// status) for a ptrace stop. Must be called with no PCB locks held.
pub(crate) fn notify_tracer_of_ptrace_event(
    tracer_pid: ProcessId,
    tracee_pid: ProcessId,
    stop_sig: u8,
    stop_event: u8,
) {
    let Some(tracer_arc) = get_process(tracer_pid) else {
        return;
    };
    let (tracer_pid_ns, tracer_user_ns) = {
        let tracer = tracer_arc.lock();
        let pid_ns = crate::pid_namespace::owning_namespace(&tracer.pid_ns_chain)
            .unwrap_or_else(|| Arc::clone(&crate::pid_namespace::ROOT_PID_NAMESPACE));
        (pid_ns, Arc::clone(&tracer.user_ns))
    };
    let (view_pid, view_uid) = if let Some(tracee_arc) = get_process(tracee_pid) {
        let tracee = tracee_arc.lock();
        let vp = tracee.wait_pid_in_namespace(&tracer_pid_ns).unwrap_or(0);
        let host_uid = tracee
            .shared_credentials()
            .try_read()
            .and_then(|c| tracee.user_ns.map_uid_from_ns(c.uid));
        let vu = host_uid
            .and_then(|kuid| tracer_user_ns.map_uid_to_ns(kuid))
            .unwrap_or(65534);
        (vp, vu)
    } else {
        (0, 65534)
    };
    let cld_status = ((stop_event as i32) << 8) | (stop_sig as i32);
    notify_tracer_of_ptrace_event_with_info(
        tracer_pid, tracee_pid, view_pid, view_uid, 4, // CLD_TRAPPED
        cld_status,
    );
}

/// Wake a tracer waiting in `wait4`/`waitid` and send `SIGCHLD` with an
/// explicit `_sigchld` `SigInfo` payload (`si_code`, `si_pid`, `si_uid`,
/// `si_status`). Must be called with no PCB locks held.
pub(crate) fn notify_tracer_of_ptrace_event_with_info(
    tracer_pid: ProcessId,
    tracee_pid: ProcessId,
    view_pid: ProcessId,
    view_uid: u32,
    cld_code: i32,
    cld_status: i32,
) {
    let Some(tracer_arc) = get_process(tracer_pid) else {
        return;
    };
    let siginfo = crate::signal::SigInfo {
        signo: crate::signal::Signal::SIGCHLD.as_u8() as i32,
        errno: 0,
        code: cld_code,
        pid: view_pid as i32,
        uid: view_uid,
        value: (cld_status as u32) as u64,
        addr: 0,
    };
    let _ = crate::signal::send_signal_kernel_with_info(
        tracer_pid,
        crate::signal::Signal::SIGCHLD,
        siginfo,
    );
    let (mut wake_tracer, tracer_group, single_member) = {
        let mut tracer_proc = tracer_arc.lock();
        let (woke, group, single) = notify_parent_pcb_for_child_exit(
            &mut tracer_proc,
            tracee_pid,
            crate::get_ticks(),
            false,
        );
        (woke, group, single)
    };
    if !single_member {
        wake_tracer |= wake_group_child_waiters(&tracer_group, tracee_pid);
    }
    if wake_tracer {
        let _ = crate::signal::kernel_kick_published();
    }
}

/// Generation-bound cached exit report for a non-child tracee whose zombie was
/// reaped by its natural parent before the tracer called `wait4`/`waitid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PtraceExitReport {
    pub global_pid: ProcessId,
    /// Strictly monotonic PCB generation uniquely identifying this exited tracee
    /// across PID reuse so concurrent waiters always settle their exact claim.
    pub tracee_generation: u64,
    pub view_pid: ProcessId,
    pub pgid: ProcessId,
    pub exit_code: i32,
    /// Non-zero signal number when the tracee was killed by a signal (so `wait4`
    /// reports `WIFSIGNALED` and `waitid` reports `CLD_KILLED`).
    pub term_sig: u8,
    /// Host-mapped global KUID captured at tracee exit so `waitid` translates
    /// `si_uid` into the waiting tracer's user namespace even after reap.
    pub host_uid: Option<u32>,
    /// Atomically claimed by a consuming waiter before copying status to
    /// userspace (restored on copyout error; untouched by `WNOWAIT`).
    pub claimed: bool,
}

/// Reserve capacity in `tracer.ptrace_exit_reports` for every currently
/// outstanding attachment plus one new attachment, so later natural-parent
/// reaps under memory pressure never lose an exit report.
pub(crate) fn reserve_ptrace_report_slot_locked(tracer: &mut Process) -> Result<(), SyscallError> {
    let needed = tracer
        .ptrace_exit_reports
        .len()
        .checked_add(tracer.ptrace_attached_count)
        .and_then(|n| n.checked_add(1))
        .ok_or(SyscallError::ENOMEM)?;
    let extra = needed.saturating_sub(tracer.ptrace_exit_reports.len());
    if extra > 0 {
        tracer
            .ptrace_exit_reports
            .try_reserve(extra)
            .map_err(|_| SyscallError::ENOMEM)?;
    }
    Ok(())
}

/// Restore an intercepted signal and its (possibly `PTRACE_SETSIGINFO`-edited)
/// `SigInfo` when a tracer exits implicitly while a tracee is parked in a
/// signal-delivery stop with `PTRACE_O_EXITKILL` clear.
pub(crate) fn restore_signal_stop_on_implicit_detach_locked(
    proc: &mut Process,
    was_signal_stop: bool,
    stop_sig: u8,
    si_valid: bool,
    si_bytes: &[u8; 128],
) {
    if !was_signal_stop || !proc.ptrace_stopped {
        return;
    }
    let Ok(intercepted_sig) = crate::signal::Signal::from_raw(stop_sig as i32) else {
        return;
    };
    if intercepted_sig == crate::signal::Signal::SIGKILL {
        return;
    }
    let restored_si = if si_valid {
        crate::signal::SigInfo::from_wire_bytes(intercepted_sig.as_i32(), si_bytes)
    } else {
        crate::signal::SigInfo::default_for(intercepted_sig)
    };
    proc.stage_ptrace_restored_signal(intercepted_sig, restored_si);
}

/// Detach every live tracee owned by `(tracer_pid, tracer_generation)` on tracer
/// exit. Allocation-free, single table pass in canonical `PROCESS_TABLE -> Process`
/// order, honoring `PTRACE_O_EXITKILL` and resuming only debugger-owned ptrace
/// stops (leaving independent job-control stops intact).
fn detach_ptrace_tracees_on_tracer_exit(tracer_pid: ProcessId, tracer_generation: u64) {
    let now_tick = crate::get_ticks();
    let mut fatal_post = FatalExitPost::None;
    let mut needs_kick = false;
    {
        let table = PROCESS_TABLE.read();
        for slot in table.iter() {
            let Some(arc) = slot else {
                continue;
            };
            let mut proc = arc.lock();
            if proc.tracer_pid == Some(tracer_pid) && proc.tracer_generation == tracer_generation {
                let tracee_pid = proc.pid;
                let tracee_gen = proc.generation;
                let opts = core::mem::take(&mut proc.ptrace_options);
                proc.ptrace_single_step = false;
                let was_forced_tf = core::mem::take(&mut proc.ptrace_forced_tf);
                let was_listening = core::mem::take(&mut proc.ptrace_listening);
                let was_signal_stop = core::mem::take(&mut proc.ptrace_in_signal_stop);
                let stop_sig = proc.ptrace_stop_sig;
                let si_valid = proc.ptrace_siginfo_valid;
                let si_bytes = proc.ptrace_siginfo;
                proc.tracer_pid = None;
                proc.tracer_generation = 0;
                proc.ptrace_privileged_attach = false;
                proc.ptrace_seized = false;
                proc.ptrace_syscall_stop = false;
                proc.ptrace_request_stop_sig = 0;
                proc.ptrace_stop_event_code = 0;
                proc.ptrace_eventmsg = 0;
                proc.ptrace_stop_pending = false;
                proc.ptrace_stop_seq = 0;
                proc.ptrace_stop_sig = 0;
                // Keep `ptrace_irq_rip_rflags`, `ptrace_injected_sig`, and
                // `ptrace_injected_siginfo` intact for surviving tracees so
                // any `PTRACE_SETREGS` RIP/RFLAGS edits and any tracer-approved
                // pending signal are still delivered (matching explicit detach).
                proc.ptrace_syscall_orig_valid = false;
                proc.ptrace_in_group_stop = false;
                proc.ptrace_listening = false;
                proc.ptrace_interrupt_pending = false;
                proc.ptrace_group_stop_sig = 0;
                proc.ptrace_siginfo_valid = false;
                proc.ptrace_siginfo_uid_pending = false;
                dec_active_ptrace_count();
                if (opts & PTRACE_O_EXITKILL_BIT) != 0 {
                    proc.ptrace_injected_sig = None;
                    proc.ptrace_injected_siginfo = None;
                    proc.ptrace_deferred_sig = None;
                    proc.ptrace_interrupt_restart = false;
                    proc.ptrace_disarm_tf = false;
                    if proc.ptrace_restart_deadline.take().is_some() {
                        dec_active_ptrace_restart_deadlines();
                    }
                    proc.ptrace_stopped = false;
                    // PTRACE_O_EXITKILL terminates the entire tracee thread group
                    // (matching ordinary SIGKILL group-fatal semantics).
                    proc.group_fatal = true;
                    proc.term_sig = crate::signal::Signal::SIGKILL.as_u8();
                    // Signal 9 (SIGKILL) fatal exit encoding (128 + 9 = 137).
                    fatal_post =
                        fatal_post.merge(request_process_exit_locked(&mut proc, 128 + 9, now_tick));
                } else {
                    if was_forced_tf {
                        const RFLAGS_TF_BIT: u64 = 1 << 8;
                        let mut cleared_in_frame = false;
                        if let Some((_, rf)) = proc.ptrace_irq_rip_rflags.rip_rflags_mut() {
                            *rf &= !RFLAGS_TF_BIT;
                            cleared_in_frame = true;
                        } else if proc.ptrace_stopped
                            && proc.saved_frame_ptr != 0
                            && proc.saved_frame_owner == tracee_pid as u64
                        {
                            // SAFETY: tracee is parked in a syscall-entry/exit ptrace
                            // stop (no `ptrace_irq_rip_rflags` overlay), so `r11` holds
                            // user `RFLAGS` on its pinned kernel-stack `SyscallFrame`.
                            unsafe {
                                (*(proc.saved_frame_ptr as *mut crate::syscall::SyscallFrame))
                                    .r11 &= !RFLAGS_TF_BIT;
                            }
                            cleared_in_frame = true;
                        }
                        if !cleared_in_frame {
                            // Tracee was already running with debugger-armed TF:
                            // disarm TF on its next Ring-3 `#DB` trap cleanly.
                            proc.ptrace_disarm_tf = true;
                        }
                    }
                    if proc.ptrace_stopped {
                        // Implicit detach during a signal-delivery stop preserves
                        // the intercepted signal and its siginfo (unlike explicit
                        // `PTRACE_CONT(0)`/`PTRACE_DETACH(0)` which suppress it).
                        restore_signal_stop_on_implicit_detach_locked(
                            &mut proc,
                            was_signal_stop,
                            stop_sig,
                            si_valid,
                            &si_bytes,
                        );
                        // Retain `ptrace_interrupt_restart` and `ptrace_restart_deadline`
                        // on surviving tracees so `finish_syscall_tail` can restart a
                        // `PTRACE_INTERRUPT`-unwound timed wait against its original
                        // deadline after implicit detach.
                        needs_kick |= resume_ptrace_stop_locked(&mut proc, tracee_pid, tracee_gen);
                    } else if was_listening && !proc.stopped && proc.state == ProcessState::Stopped
                    {
                        proc.enter_ready_at(now_tick);
                        clear_stopped_locked(&mut proc);
                        needs_kick = true;
                    }
                }
            }
        }
    }
    bump_syscall_slow_event_seq();
    let kicked_by_fatal = finish_process_exit_request(fatal_post);
    if needs_kick && !kicked_by_fatal {
        let _ = crate::signal::kernel_kick_published();
    }
}

/// Collect PIDs of live or exited non-child tracees currently attached to
/// `(tracer_pid, tracer_generation)` that are not already in `existing_children`.
/// Uses fallible `AdmittedVec` (`HeapClass::CoreProcess`) and propagates
/// admission failures (`Err(())`) so waiters never silently observe `ECHILD`.
pub(crate) fn collect_ptrace_tracees(
    tracer_pid: ProcessId,
    tracer_generation: u64,
    existing_children: &[ProcessId],
) -> Result<AdmittedVec<ProcessId>, ()> {
    let mut out = AdmittedVec::new(HeapClass::CoreProcess);
    if active_ptrace_count() == 0 {
        return Ok(out);
    }
    let table = PROCESS_TABLE.read();
    for slot in table.iter() {
        let Some(arc) = slot else {
            continue;
        };
        let proc = arc.lock();
        let owned_live =
            proc.tracer_pid == Some(tracer_pid) && proc.tracer_generation == tracer_generation;
        let owned_exited = proc.ptrace_exit_tracer == Some((tracer_pid, tracer_generation));
        if (owned_live || owned_exited) && !existing_children.contains(&proc.pid) {
            out.try_push(proc.pid).map_err(|_| ())?;
        }
    }
    Ok(out)
}

/// GAP-5 G8 (review D3): a child of a member of `group` became reportable.
/// Count the report, and wake every member sleeping in a wait for any child or
/// for `child_pid`. Returns whether one was woken (the caller kicks). Process
/// context, no lock held; scans the table only while a member waits.
pub(crate) fn wake_group_child_waiters(group: &Arc<ThreadGroup>, child_pid: ProcessId) -> bool {
    // lint-fetch-add: allow (a change counter, compared only for inequality)
    group.child_events.fetch_add(1, Ordering::SeqCst);
    if group.child_waiters.load(Ordering::SeqCst) == 0 {
        return false;
    }
    let mut woke = false;
    let table = PROCESS_TABLE.lock();
    let now_tick = crate::get_ticks();
    for slot in table.iter() {
        let Some(arc) = slot else {
            continue;
        };
        let mut proc = arc.lock();
        if !Arc::ptr_eq(&proc.thread_group, group) {
            continue;
        }
        woke |= proc.wake_for_child_exit(child_pid, now_tick);
    }
    woke
}

/// GAP-5 slice 4 G7: the task of `pid`'s thread group that receives a
/// process-directed signal whose mask bit is `bit`. Pending sets stay per task,
/// so the choice is made at generation time: `pid` itself if it does not block
/// the signal, else another live member that does not, else `pid` if it is
/// still live (the signal waits there), else any live member. A single-task
/// group returns `pid` without scanning. Call with no lock held.
pub fn select_process_directed_target(pid: ProcessId, bit: u64) -> ProcessId {
    let Some(process) = get_process(pid) else {
        return pid;
    };
    let group = {
        let proc = process.lock();
        if proc.thread_group.members() <= 1 {
            return pid;
        }
        Arc::clone(&proc.thread_group)
    };
    drop(process);

    let table = PROCESS_TABLE.lock();
    select_process_directed_target_locked(&table, pid, &group, bit)
}

/// The scan behind `select_process_directed_target`, with PROCESS_TABLE held.
/// A member that already has a posted fatal exit (exit_group, a group kill,
/// the exec drain) is about to die, named or not, and is never chosen: the
/// signal would be lost with it. While the leader drains the group for exec,
/// only the leader is chosen, since every other member is being ended (and
/// may already have consumed its posted exit on the way out).
fn select_process_directed_target_locked(
    table: &AdmittedVec<Option<ProcessArc>>,
    pid: ProcessId,
    group: &Arc<ThreadGroup>,
    bit: u64,
) -> ProcessId {
    let draining = group.exec_draining();
    let mut preferred_live = false;
    let mut first_unblocked = None;
    let mut first_live = None;
    for (member, slot) in table.iter().enumerate() {
        let Some(arc) = slot else {
            continue;
        };
        let proc = arc.lock();
        if !Arc::ptr_eq(&proc.thread_group, group)
            || matches!(
                proc.state,
                ProcessState::Provisioning | ProcessState::Zombie | ProcessState::Terminated
            )
            || (draining && proc.tgid != member)
            || proc.pending_kill.load(Ordering::Acquire)
        {
            continue;
        }
        // A member inside a handler cannot take a caught signal until the
        // handler returns (review D3): prefer one that can.
        let unblocked = proc.blocked & bit == 0 && !proc.in_signal_handler;
        drop(proc);
        if member == pid {
            if unblocked {
                return pid;
            }
            preferred_live = true;
        } else if unblocked && first_unblocked.is_none() {
            first_unblocked = Some(member);
        }
        first_live.get_or_insert(member);
    }
    first_unblocked
        .or(preferred_live.then_some(pid))
        .or(first_live)
        .unwrap_or(pid)
}

/// GAP-5 slice 4 G7: job control is process-wide. Carry a stop applied to `pid`
/// (`resume == false`) or a SIGCONT resume (`resume == true`) to every other
/// live member of its group. Returns whether a reschedule kick is needed. A
/// single-task group does nothing. Call with no lock held.
pub(crate) fn propagate_group_job_control(pid: ProcessId, resume: bool) -> bool {
    let Some(process) = get_process(pid) else {
        return false;
    };
    let group = {
        let proc = process.lock();
        if proc.thread_group.members() <= 1 {
            return false;
        }
        Arc::clone(&proc.thread_group)
    };
    drop(process);

    let table = PROCESS_TABLE.lock();
    let mut kick = false;
    for (member, slot) in table.iter().enumerate() {
        if member == pid {
            continue;
        }
        let Some(arc) = slot else {
            continue;
        };
        let mut proc = arc.lock();
        if !Arc::ptr_eq(&proc.thread_group, &group)
            || matches!(
                proc.state,
                ProcessState::Provisioning | ProcessState::Zombie | ProcessState::Terminated
            )
        {
            continue;
        }
        if resume {
            let generation = proc.generation;
            kick |= resume_job_control_locked(&mut proc, member, generation);
        } else {
            // A posted fatal exit wins over the stop (RF178-35 precedence).
            let _ = try_mark_job_control_stopped_locked(&mut proc);
        }
    }
    kick
}

/// GAP-5 G7 (review D3, Linux `retarget_shared_pending`): choose another live
/// member of `pid`'s group that does not block one of the group's pending
/// signals, mark it as the chosen member and wake it if it waits. Called when
/// the chosen task exits or blocks the signals it was chosen for. A member
/// inside a handler is not chosen (it cannot take a caught signal until the
/// handler returns, and takes it then by itself).
pub(crate) fn retarget_shared_signals(pid: ProcessId, group: &Arc<ThreadGroup>) -> bool {
    // A lone task has no one to hand to; skip the table scan.
    if group.exiting.load(Ordering::Acquire) || group.members() <= 1 {
        return false;
    }
    let pending = group.shared_pending();
    if pending == 0 {
        return false;
    }
    let mut kick = false;
    {
        let table = PROCESS_TABLE.lock();
        let now_tick = crate::get_ticks();
        for (member, slot) in table.iter().enumerate() {
            if member == pid {
                continue;
            }
            let Some(arc) = slot else {
                continue;
            };
            let mut proc = arc.lock();
            if !Arc::ptr_eq(&proc.thread_group, group)
                || !proc.group_live
                || proc.pending_kill.load(Ordering::Acquire)
                || matches!(
                    proc.state,
                    ProcessState::Provisioning | ProcessState::Zombie | ProcessState::Terminated
                )
                || proc.in_signal_handler
                || pending & !proc.blocked == 0
            {
                continue;
            }
            proc.shared_chosen |= pending & !proc.blocked;
            if proc.state == ProcessState::Blocked && !proc.stopped {
                proc.enter_ready_at(now_tick);
                kick = true;
            }
            break;
        }
    }
    if kick {
        let _ = crate::signal::kernel_kick_published();
    }
    kick
}

/// GAP-5 slice 4 G1: one bit per PID for exited non-leader threads awaiting
/// reap. Nothing else reaps them (`wait*` reaps leaders only), and a PID is not
/// recycled before it is reaped, so a bit always names the same zombie.
const THREAD_AUTOREAP_WORDS: usize = PID_MAX / 64 + 1;
static THREAD_AUTOREAP: [AtomicU64; THREAD_AUTOREAP_WORDS] =
    [const { AtomicU64::new(0) }; THREAD_AUTOREAP_WORDS];
static THREAD_AUTOREAP_PENDING: AtomicBool = AtomicBool::new(false);

fn mark_thread_autoreap(pid: ProcessId) {
    let Some(word) = THREAD_AUTOREAP.get(pid / 64) else {
        // allocate_global_pid never exceeds PID_MAX; fail loudly in debug and
        // leave the zombie for diagnosis rather than index out of bounds.
        debug_assert!(false, "GAP-5 G1: thread pid {} beyond PID_MAX", pid);
        return;
    };
    word.fetch_or(1u64 << (pid % 64), Ordering::AcqRel);
    THREAD_AUTOREAP_PENDING.store(true, Ordering::Release);
    crate::scheduler_hook::notify_deferred_work(
        crate::scheduler_hook::DEFERRED_BIT_THREAD_AUTOREAP,
    );
}

/// Whether `pid` is an exited non-leader thread waiting for
/// `drain_thread_autoreap` (lock-free; the scheduler asks at a switch).
pub fn is_thread_autoreap_marked(pid: ProcessId) -> bool {
    THREAD_AUTOREAP
        .get(pid / 64)
        .is_some_and(|word| word.load(Ordering::Acquire) & (1u64 << (pid % 64)) != 0)
}

/// GAP-5 stress fix (ring3-mm on one CPU, 2026-10-21): a task that waits
/// `Blocked` with nothing else runnable keeps its CPU (the scheduler hands only
/// a terminal task to the idle context), so the idle loop's process-context
/// drains never run while it spins, and it may be waiting for exactly that
/// work: a task killed at a timer interrupt sits in the IRQ-kill non-runnable
/// set until `drain_deferred_irq_terminates` ends it, and an exited thread
/// waits for `drain_thread_autoreap`. The scheduler hands a timer-killed task
/// to the idle context, whose next pass ends it, but a pass that finds it still
/// on its CPU leaves it for later. The wait4/waitid loops, the exec drain and
/// `WaitQueue::block_until_resolved` run this on every pass (process context,
/// IRQs enabled, no lock held, as at syscall return).
pub fn run_blocked_wait_drains() {
    drain_deferred_irq_terminates();
    drain_thread_autoreap();
}

/// C3 repair 3: work for `run_blocked_wait_drains` is flagged. A blocked
/// waiter does not halt while it is (`wait_kick::halt_blocked_wait`).
#[inline]
pub fn blocked_wait_work_pending() -> bool {
    DEFERRED_IRQ_KILL_PENDING.load(Ordering::Acquire)
        || THREAD_AUTOREAP_PENDING.load(Ordering::Acquire)
}

/// GAP-5 slice 4 G1: reap exited non-leader threads. Runs from the
/// process-context deferred drain (IRQs enabled, no lock held), never on the
/// dying thread's own stack. A thread still switching out stays marked for the
/// next drain.
pub fn drain_thread_autoreap() {
    // Blocked waits call this on every pass: read before the swap so an idle
    // pass does not take the shared line exclusive.
    if !THREAD_AUTOREAP_PENDING.load(Ordering::Acquire)
        || !THREAD_AUTOREAP_PENDING.swap(false, Ordering::AcqRel)
    {
        return;
    }
    let mut deferred = false;
    for (word_index, word) in THREAD_AUTOREAP.iter().enumerate() {
        let mut bits = word.load(Ordering::Acquire);
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let mask = 1u64 << bit;
            let pid = word_index * 64 + bit;

            // A set bit always names a torn-down zombie non-leader: only
            // terminate_process sets it, and only a drain that claimed it (below)
            // reaps the task. The fallback arms therefore never clear a bit:
            // between this check and a clear, the PID could be recycled into a
            // new thread that sets it again.
            let generation = match get_process(pid) {
                None => continue,
                Some(process) => {
                    let proc = process.lock();
                    if proc.tgid == pid || proc.state != ProcessState::Zombie {
                        continue;
                    }
                    let ready = proc.teardown_done.load(Ordering::Acquire)
                        && !proc.on_cpu.load(Ordering::Acquire)
                        && !proc.switch_reap_pending.load(Ordering::Acquire);
                    if !ready {
                        deferred = true;
                        continue;
                    }
                    proc.generation
                }
            };

            // Claim: of several CPUs draining at once, only the one that clears
            // the bit reaps. A drain whose stale snapshot still shows the bit
            // must not reap a recycled PID (possibly an unrelated zombie leader
            // its parent has yet to wait for).
            if word.fetch_and(!mask, Ordering::AcqRel) & mask == 0 {
                continue;
            }
            cleanup_zombie(pid);
            // A refused reap leaves this same task (same generation) in place;
            // mark it again rather than leak it. A different generation means
            // the PID was reaped and reused, and is not ours to mark.
            let still_ours = get_process(pid).is_some_and(|process| {
                let proc = process.lock();
                proc.generation == generation && proc.state == ProcessState::Zombie
            });
            if still_ours {
                word.fetch_or(mask, Ordering::AcqRel);
                deferred = true;
            }
        }
    }
    if deferred {
        THREAD_AUTOREAP_PENDING.store(true, Ordering::Release);
        crate::scheduler_hook::notify_deferred_work(
            crate::scheduler_hook::DEFERRED_BIT_THREAD_AUTOREAP,
        );
    }
}

/// F.1 PID Namespace: 将孤儿进程重新分配给正确的 init 进程
///
/// Orphans are reparented to the init process of their owning PID namespace,
/// not necessarily global PID 1. This ensures getppid() returns a valid PID
/// that is visible within the process's namespace.
/// GAP-5 G8: the PID-namespace chain a group leader left in its PCB because it
/// exited before the group's last live member (the caller). Empty when the
/// leader detached its chain itself. Call with no lock held.
fn take_deferred_leader_chain(
    tgid: ProcessId,
    group: &Arc<ThreadGroup>,
) -> AdmittedVec<crate::pid_namespace::PidNamespaceMembership> {
    let empty = AdmittedVec::new(HeapClass::CoreProcess);
    let Some(leader) = get_process(tgid) else {
        return empty;
    };
    let mut leader = leader.lock();
    if !Arc::ptr_eq(&leader.thread_group, group) || leader.state != ProcessState::Zombie {
        return empty;
    }
    core::mem::replace(&mut leader.pid_ns_chain, empty)
}

/// GAP-5 G8: a live (not provisioning, exiting or reaped) member of `group`
/// other than `exclude`, preferring none in particular. Caller holds
/// PROCESS_TABLE and no PCB lock; each member is locked one at a time.
fn live_group_member_locked(
    table: &[Option<ProcessArc>],
    group: &Arc<ThreadGroup>,
    exclude: ProcessId,
) -> Option<ProcessId> {
    if group.live() == 0 {
        return None;
    }
    for (member, slot) in table.iter().enumerate() {
        if member == exclude {
            continue;
        }
        let Some(arc) = slot else {
            continue;
        };
        let proc = arc.lock();
        if Arc::ptr_eq(&proc.thread_group, group)
            && !matches!(
                proc.state,
                ProcessState::Provisioning | ProcessState::Zombie | ProcessState::Terminated
            )
        {
            return Some(member);
        }
    }
    None
}

/// GAP-5 G8: the task that should adopt orphans for candidate reaper `cand`:
/// `cand` itself if live, or, when `cand` is a group leader that exited before
/// its group's last thread (a multi-threaded namespace init), a live member of
/// its group, as Linux moves `child_reaper` to a surviving thread. Caller holds
/// PROCESS_TABLE and no PCB lock.
fn resolve_reaper_locked(table: &[Option<ProcessArc>], cand: ProcessId) -> Option<ProcessId> {
    let arc = table.get(cand)?.as_ref()?;
    let group = {
        let proc = arc.lock();
        match proc.state {
            ProcessState::Zombie if proc.tgid == cand && proc.thread_group.live() > 0 => {
                Arc::clone(&proc.thread_group)
            }
            ProcessState::Zombie | ProcessState::Terminated => return None,
            _ => return Some(cand),
        }
    };
    live_group_member_locked(table, &group, cand)
}

fn reparent_orphans(orphans: &[ProcessId], dying_pid: ProcessId, dying_group: &Arc<ThreadGroup>) {
    const ROOT_INIT_PID: ProcessId = 1;
    // Bound on namespace nesting (root + MAX_PID_NS_LEVEL levels) ⇒ heap-free
    // candidate buffer, so this teardown-path function never allocates.
    const MAX_REAPER_CANDS: usize = crate::pid_namespace::MAX_PID_NS_LEVEL as usize + 1;

    // R160-4 FIX: Single PROCESS_TABLE lock acquisition for the entire
    // reparenting batch. The previous 3-lock-per-orphan pattern had a race:
    // between updating child.ppid and pushing to adopter.children, the adopter
    // could terminate on another CPU → child stuck with ppid pointing to a dead
    // process and never added to any children list → permanent zombie leak.
    //
    // R171-S-R170-5-01 FIX (SLICE 3): rewritten to resolve a LIVE reaper.
    // INVARIANTS (lock discipline — the residual-KILL fix):
    //   * NEVER hold the child PCB lock and an adopter PCB lock simultaneously.
    //     Holding both self-deadlocks deterministically when the orphan IS global
    //     pid 1 (`table.get(1)` returns the same `Arc<Mutex<Process>>` as the
    //     child), wedging PROCESS_TABLE for every CPU.
    //   * Skip any adopter candidate equal to the orphan itself (no self-parent)
    //     or to `dying_pid` (it has already drained its own children list).
    //   * Adopter liveness is "present AND not Zombie/Terminated", checked under
    //     the adopter lock in `try_commit_reaper`.
    // Candidates are the orphan's per-namespace inits, nearest first (leaf → root),
    // snapshotted under the child lock which is then DROPPED before any adopter is
    // touched; namespaces that are shutting down are skipped.
    let table = PROCESS_TABLE.lock();

    // GAP-5 G8: a thread's children go to a surviving thread of its group
    // first (Linux find_alive_thread), so they stay the process's children.
    let sibling = live_group_member_locked(&table, dying_group, dying_pid);
    let mut woke_adopter = false;

    for &child_pid in orphans {
        let child_arc = match table.get(child_pid).and_then(|s| s.clone()) {
            Some(arc) => arc,
            None => continue,
        };
        // GAP-5 G8 (review D2): a thread of the group may have reaped this
        // child after the snapshot, and its pid may have been reused. Only a
        // child that still names the dying task is ours to move.
        if child_arc.lock().ppid != dying_pid {
            continue;
        }
        if let Some(sibling) = sibling {
            if sibling != child_pid {
                if let Some(woke) = try_commit_reaper(&table, &child_arc, child_pid, sibling) {
                    woke_adopter |= woke;
                    continue;
                }
            }
        }

        // STEP 1: heap-free candidate snapshot (leaf → root); child lock dropped
        // before any adopter is resolved.
        let mut cands: [Option<ProcessId>; MAX_REAPER_CANDS] = [None; MAX_REAPER_CANDS];
        let mut n = 0usize;
        {
            let child = child_arc.lock();
            for m in child.pid_ns_chain.iter().rev() {
                if n >= cands.len() {
                    break;
                }
                if m.ns.is_shutting_down() {
                    continue; // never adopt onto a namespace that is tearing down
                }
                if let Some(c) = m.ns.init_global_pid() {
                    cands[n] = Some(c);
                    n += 1;
                }
            }
        } // child PCB lock dropped here

        // STEP 2: commit to the first LIVE candidate that is neither the orphan
        // itself nor the dying parent.
        let mut committed = false;
        let mut woke_any_adopter = false;
        for slot in cands.iter().take(n) {
            let cand = match *slot {
                Some(c) => c,
                None => continue,
            };
            if cand == child_pid || cand == dying_pid {
                continue;
            }
            // GAP-5 G8: a multi-threaded init whose leader already exited is
            // still the reaper; one of its live threads adopts.
            let Some(reaper) = resolve_reaper_locked(&table, cand) else {
                continue;
            };
            if reaper == child_pid || reaper == dying_pid {
                continue;
            }
            if let Some(woke) = try_commit_reaper(&table, &child_arc, child_pid, reaper) {
                committed = true;
                woke_any_adopter |= woke;
                break;
            }
        }

        // STEP 3: root-init fallback — SAME one-lock-at-a-time protocol.
        //
        // Prefer the root namespace's REGISTERED init (published by
        // `assign_pid_chain` when root pid 1 is created) over the bare
        // ROOT_INIT_PID constant. The registration is identity-checked and
        // cleared on detach, so it cannot name a recycled pid; the constant is
        // only a last resort for very early boot, before pid 1 exists.
        let root_init = crate::pid_namespace::ROOT_PID_NAMESPACE
            .init_global_pid()
            .unwrap_or(ROOT_INIT_PID);

        if !committed {
            if child_pid == root_init {
                // pid 1 can never be its own reaper.
                reparent_logged_leak(&child_arc, child_pid, root_init);
            } else if let Some(woke) = resolve_reaper_locked(&table, root_init).and_then(|reaper| {
                (reaper != child_pid && reaper != dying_pid)
                    .then(|| try_commit_reaper(&table, &child_arc, child_pid, reaper))
                    .flatten()
            }) {
                woke_any_adopter |= woke;
            } else {
                // root init absent / Zombie / Terminated: fail SAFE (deterministic
                // ppid, no dead-slot push) rather than panic — a panic on the teardown
                // path would re-open the abandonment class this slice closes.
                reparent_logged_leak(&child_arc, child_pid, root_init);
            }
        }
        if woke_any_adopter {
            woke_adopter = true;
        }
    }

    drop(table);

    if woke_adopter {
        let _ = crate::signal::kernel_kick_published();
    }

    if !orphans.is_empty() {
        klog!(Info, "Reparented {} orphan process(es)", orphans.len());
    }
}

/// R171-S-R170-5-01 FIX (SLICE 3): link `child_pid` under live reaper `cand`, then
/// set the child's ppid — each under its OWN PCB lock, NEVER both held at once (the
/// residual-KILL fix). Returns `None` (⇒ advance the candidate cursor) if `cand` is
/// absent from the table or is not a live reaper (Zombie/Terminated), or
/// `Some(woke)` on adoption indicating whether an adopter waiter was woken for an
/// already-reapable zombie.
///
/// The liveness check and the children push are one adopter-lock hold, atomic
/// against the adopter's own teardown (which sets Zombie and drains its children
/// list under the same PCB lock): we either push before it drains (our child rides
/// along and is re-reparented by the adopter) or observe Zombie and skip.
fn try_commit_reaper(
    table: &[Option<ProcessArc>],
    child_arc: &ProcessArc,
    child_pid: ProcessId,
    cand: ProcessId,
) -> Option<bool> {
    let adopter = match table.get(cand) {
        Some(Some(a)) => a.clone(),
        _ => return None,
    };
    {
        let mut adopter_proc = adopter.lock();
        if matches!(
            adopter_proc.state,
            ProcessState::Zombie | ProcessState::Terminated
        ) {
            return None; // dead/Zombie adopter ⇒ advance the cursor
        }
        if !adopter_proc.children.contains(&child_pid) {
            if adopter_proc.children.try_reserve(1).is_ok() {
                adopter_proc
                    .children
                    .push_reserved(child_pid)
                    .expect("reparent child reservation disappeared");
            } else {
                adopter_proc.children_incomplete = true;
            }
        }
    } // adopter PCB lock dropped BEFORE the child lock — never both at once
    let (zombie_reportable, still_switching_out) = {
        let mut child = child_arc.lock();
        child.ppid = cand;
        bump_syscall_slow_event_seq();
        let reportable = child.state == ProcessState::Zombie
            && child.teardown_done.load(Ordering::Acquire)
            && child.tgid == child_pid
            && child.thread_group.members() == 1;
        let switching = child.on_cpu.load(Ordering::Acquire)
            || child.switch_reap_pending.load(Ordering::Acquire);
        (reportable, switching)
    };
    if !zombie_reportable {
        return Some(false);
    }

    // Adoption of a torn-down zombie leader:
    // - Single-member adopter: bump `child_events` under the adopter's PCB lock
    //   so any concurrent `wait_reap_core_with_parent` re-snapshots `children`,
    //   and wake the adopter immediately when the child is already off-CPU
    //   (if `still_switching_out`, `wake_reaper_after_switch` retries after
    //   seeing the updated `child.ppid` and wakes the adopter once reapable).
    // - Multi-threaded adopter: bump `child_events` FIRST, then scan ALL group
    //   members (including `adopter` itself) so neither `adopter` nor any
    //   `wait_reap_group` sibling can observe the stale event counter and sleep
    //   — even when `still_switching_out` is still set (since the scheduler's
    //   switch-out handoff only wakes the direct adopter PCB).
    let now_tick = crate::get_ticks();
    let (mut woke, adopter_group, single_member) = {
        let mut adopter_proc = adopter.lock();
        let group = Arc::clone(&adopter_proc.thread_group);
        let single = adopter_proc.state != ProcessState::Terminated && group.members() <= 1;
        let woke = if single {
            // lint-fetch-add: allow (a change counter, compared only for inequality)
            group.child_events.fetch_add(1, Ordering::SeqCst);
            if still_switching_out {
                false
            } else {
                adopter_proc.wake_for_child_exit(child_pid, now_tick)
            }
        } else {
            false
        };
        (woke, group, single)
    };
    if !single_member {
        // lint-fetch-add: allow (a change counter, compared only for inequality)
        adopter_group.child_events.fetch_add(1, Ordering::SeqCst);
        if adopter_group.child_waiters.load(Ordering::SeqCst) > 0 {
            for slot in table.iter() {
                let Some(arc) = slot else {
                    continue;
                };
                let mut proc = arc.lock();
                if Arc::ptr_eq(&proc.thread_group, &adopter_group) {
                    woke |= proc.wake_for_child_exit(child_pid, now_tick);
                }
            }
        }
    }
    Some(woke)
}

/// R171-S-R170-5-01 FIX (SLICE 3): no live reaper exists. Set a deterministic ppid
/// (so getppid is well-defined) WITHOUT pushing into any dead/absent adopter's
/// children list, and log the orphan as leaked. Child PCB lock alone.
fn reparent_logged_leak(child_arc: &ProcessArc, child_pid: ProcessId, fallback_pid: ProcessId) {
    {
        let mut child = child_arc.lock();
        child.ppid = fallback_pid;
        bump_syscall_slow_event_seq();
    }
    klog_force!(
        "R171-S: orphan {} has no live reaper; ppid set to {} (logged leak)",
        child_pid,
        fallback_pid
    );
}

/// F.1 PID Namespace: Handle cascade killing when a namespace init dies
///
/// When the init process (PID 1) of a namespace exits, all other processes
/// in that namespace receive SIGKILL. This is Linux semantics to ensure
/// proper namespace teardown.
///
/// # Arguments
///
/// * `dying_pid` - The global PID of the exiting process
/// * `pid_ns_chain` - The namespace membership chain of the exiting process
fn handle_namespace_init_death(
    dying_pid: ProcessId,
    pid_ns_chain: &[crate::pid_namespace::PidNamespaceMembership],
) {
    // R115-2 FIX: Namespace teardown MUST unconditionally kill all members
    // regardless of credentials (the dying init may lack CAP_KILL / matching UIDs).
    //
    // R171-S-R170-5-01 FIX (SLICE 3): This cascade runs mid-teardown of `dying_pid`,
    // BEFORE `teardown_done` is published. It MUST take NO no-return path. The old
    // `send_signal_kernel(victim, SIGKILL)` routes a fatal signal through
    // `send_signal_inner`, whose `current_pid() == victim` arm calls the
    // never-returning `terminate_self_and_halt`. If a cascade victim is ever the
    // currently-running task — reachable whenever `terminate_process` is driven for
    // a NON-current pid (the never-scheduled-child cleanup and, notably, the
    // `drain_deferred_irq_terminates` path) — that arm abandons this in-flight
    // teardown: `teardown_done` is never published and the parent is never woken,
    // leaving a permanently unreapable Zombie + leaked address space/PCB. We
    // therefore route EVERY victim through the deferred, no-return-free
    // `force_remote_kill` (built on `request_process_exit`), which merely defers the
    // current task instead of self-halting it.

    // SIGKILL's exit code, identical to send_signal_kernel(SIGKILL).
    let sigkill_code = crate::signal::signal_exit_code(crate::signal::Signal::SIGKILL);

    // Check each namespace in the chain (root has no cascade).
    for membership in pid_ns_chain.iter() {
        if membership.ns.is_root() {
            continue;
        }

        if membership.ns.is_init(dying_pid) {
            // mark_shutting_down latches once: only the first init-death cascades.
            if membership.ns.mark_shutting_down() {
                // R171-S FIX: mark the whole descendant subtree shutting-down up
                // front so a member joining a nested namespace mid-cascade is never
                // adopted as a reaper by reparent_orphans (which skips is_shutting_down
                // namespaces).
                membership.ns.mark_descendants_shutting_down();

                // R104-2 FIX: Gate to prevent leaking namespace IDs + PIDs.
                kprintln!(
                    "[PID NS] Init death cascade: namespace {} is shutting down (init pid={})",
                    membership.ns.id().raw(),
                    dying_pid
                );

                // R171-S FIX: fallible enumeration — an OOM here must not panic and
                // abandon teardown; log and skip the cascade (logged leak) instead.
                let victims = match crate::pid_namespace::get_cascade_kill_pids_fallible(
                    &membership.ns,
                ) {
                    Ok(v) => v,
                    Err(_) => {
                        klog_force!(
                            "R171-S: cascade enumeration OOM for ns {} (init {}); members left un-cascaded (logged leak)",
                            membership.ns.id().raw(),
                            dying_pid
                        );
                        break;
                    }
                };

                if !victims.is_empty() {
                    // R104-2 FIX: Gate namespace cascade logging.
                    kprintln!(
                        "[PID NS] Sending SIGKILL to {} processes in namespace {}",
                        victims.len(),
                        membership.ns.id().raw()
                    );

                    for victim_pid in victims {
                        if victim_pid == dying_pid {
                            continue;
                        }
                        // R171-S FIX: deferred, no-return-free kill for EVERY victim
                        // (including the current task, which is merely deferred — never
                        // self-halted from inside this teardown).
                        force_remote_kill(victim_pid, sigkill_code, &membership.ns);
                    }
                }
            }
            // Only one namespace can have this process as init
            // (processes are init only in their owning namespace)
            break;
        }
    }
}

/// R171-S-R170-5-01 FIX (SLICE 3): Deferred, no-return-free remote kill used by the
/// namespace init-death cascade. Posts a pending exit (consumed at the victim's next
/// syscall/IRQ safe point) and applies SIGKILL un-stop semantics so a job-control-
/// stopped victim is made runnable and actually reaches that safe point — otherwise a
/// `Stopped` member of a shutting-down namespace would survive the cascade (a live
/// leak). NEVER calls the no-return self-termination path, so it cannot abandon the
/// caller's in-flight teardown even if `victim_pid` is the currently-running task.
fn force_remote_kill(
    victim_pid: ProcessId,
    exit_code: i32,
    shutting_namespace: &crate::pid_namespace::PidNamespaceArc,
) {
    // RF178-36 FIX: resolve exactly once. A namespace victim may be reaped and
    // its PID reused after this lock is released, so every later action carries
    // this Arc plus its generation instead of looking the raw PID up again.
    let Some(arc) = get_process(victim_pid) else {
        return;
    };
    let post = {
        let mut proc = arc.lock();
        // The namespace member list contains reusable numeric PIDs. Revalidate
        // membership against the resolved PCB under the same guard that posts
        // the fatal request, so PID recycling cannot kill an unrelated task.
        if !crate::pid_namespace::is_visible_in_namespace(shutting_namespace, &proc.pid_ns_chain) {
            return;
        }
        request_process_exit_locked(&mut proc, exit_code, crate::get_ticks())
    };
    let _ = finish_process_exit_request(post);
}

/// GAP-5 G8: claim zombie `pid` for one waiter; false when another waiter of
/// the parent's group already holds it. Released by `release_wait_reap` when
/// the report fails, so the zombie stays reapable.
pub(crate) fn claim_wait_reap(pid: ProcessId) -> bool {
    get_process(pid).is_some_and(|child| {
        child
            .lock()
            .wait_claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    })
}

/// GAP-5 G8: undo `claim_wait_reap` after a failed report.
pub(crate) fn release_wait_reap(pid: ProcessId) {
    if let Some(child) = get_process(pid) {
        child.lock().wait_claimed.store(false, Ordering::Release);
    }
}

/// GAP-5 (review D4): drop a child's own object that a sharing clone replaced
/// with its creator's, and return its `arc_charge_bytes` when this drop freed it
/// (the clone held the only reference), else 0. The caller returns the bytes to
/// the child's payload charge (`release_displaced_charge`), so a thread is not
/// charged for tables it gave up; the shared table stays charged to the task
/// that allocated it, the leader, which G1 frees last.
pub(crate) fn drop_displaced<T>(displaced: Arc<T>) -> usize {
    let sole = Arc::strong_count(&displaced) == 1 && Arc::weak_count(&displaced) == 0;
    drop(displaced);
    if sole {
        arc_charge_bytes::<T>().unwrap_or(0)
    } else {
        0
    }
}

/// 等待子进程
pub fn wait_process(pid: ProcessId) -> Option<i32> {
    if let Some(process) = get_process(pid) {
        let proc = process.lock();
        // R169-9: a Zombie is reapable/observable as exited ONLY after teardown
        // has been published — never report exit before teardown ran.
        if proc.state == ProcessState::Zombie
            && proc.teardown_done.load(Ordering::Acquire)
            && !proc.on_cpu.load(Ordering::Acquire)
            && !proc.switch_reap_pending.load(Ordering::Acquire)
        {
            return proc.exit_code;
        }
    }
    None
}

/// 清理僵尸进程
///
/// # Reaper Contract (H.0.9)
///
/// **SAFETY:** This function MUST ONLY be called by a **reaper** — the parent process
/// via `waitpid()`, the init reaper, or a never-scheduled child rollback path.
/// NEVER call on the currently-executing process (`current_pid() == Some(pid)`).
///
/// Self-reaping frees the active CR3 page tables and kernel stack while the calling
/// code is still executing — immediate use-after-free. A `debug_assert!` guards this
/// invariant; violations are caught in debug builds.
///
/// # Callers (audited H.0.9):
/// - `sys_wait4()` — parent reaps child (waitpid semantics)
/// - `sys_fork()`/`sys_clone()` LSM denial on fork-based child — immediately after
///   `terminate_process()`, never-scheduled (remote-only invariant holds)
/// - `sys_clone()` no-CLONE_VM PID translation failure — same as above
///
/// Pre-scheduler children created via `create_process()` (sys_clone CLONE_VM error paths,
/// main-path LSM rollback) use `cleanup_unscheduled_process()` instead.
///
/// R114-1 FIX: Two-phase reap to prevent deadlock.
///
/// Previously, `free_process_resources()` (and its IPC/futex cleanup callbacks) was called
/// while holding `PROCESS_TABLE`, causing a deterministic deadlock:
///   `PROCESS_TABLE.lock()` → `free_process_resources()` → `notify_ipc_process_cleanup()`
///   → `cleanup_process_futexes()` → `thread_group_size(tgid)` → `PROCESS_TABLE.lock()` [DEADLOCK]
///
/// The fix splits reaping into two phases:
/// - **Phase 1 (under `PROCESS_TABLE` lock):** Verify zombie state, check shared address space,
///   detach the `Arc<Mutex<Process>>` from the table via `slot.take()`, mark Terminated, and
///   capture IDs needed for cross-subsystem cleanup.
/// - **Phase 2 (without `PROCESS_TABLE` lock):** Free kernel resources, run IPC/futex/cpuset
///   cleanup callbacks, and notify the scheduler. These callbacks may safely re-lock
///   `PROCESS_TABLE` since we no longer hold it.
pub fn cleanup_zombie(pid: ProcessId) {
    // R116-3 FIX: cleanup_zombie() is designed to be called by a reaper (parent
    // via waitpid), NOT by the zombie itself. Self-reaping frees the active CR3
    // page tables and kernel stack while the calling code is still executing.
    // R117-3 FIX: Runtime guard for release builds. debug_assert! is stripped in
    // release; this `if` check prevents silent UAF if a regression reintroduces
    // self-reaping. Cost: single AtomicU32 load (current_pid()).
    if current_pid() == Some(pid) {
        klog!(
            Error,
            "SECURITY: cleanup_zombie called on self (pid={}) — refusing to prevent UAF",
            pid
        );
        return;
    }
    debug_assert!(
        current_pid() != Some(pid),
        "cleanup_zombie called on self (pid={}) — self-reaping causes UAF",
        pid
    );
    // Phase 1: Detach process from PROCESS_TABLE under lock.
    // After `slot.take()`, no other code path can look up this PID in the table,
    // so the extracted Arc is the sole remaining reference to the PCB.
    let (reap_info, retired_process_table) = {
        let mut table = PROCESS_TABLE.lock();

        // Phase 1a+1c fast path: when `memory_space == 0` or `Arc::strong_count(&proc.mm) == 1`
        // (100% of standalone `fork()` children), no other task can share this address
        // space, so we detach and mark `Terminated` in ONE `child.lock()` instead of
        // unlocking and re-locking the zombie PCB.
        let mut need_shared_scan = false;
        let mut shared_memory_space = 0usize;
        let fast_result = if let Some(slot) = table.get_mut(pid) {
            if let Some(process) = slot.as_ref() {
                let mut proc = process.lock();
                if proc.state == ProcessState::Zombie
                    && proc.teardown_done.load(Ordering::Acquire)
                    && !proc.on_cpu.load(Ordering::Acquire)
                    && !proc.switch_reap_pending.load(Ordering::Acquire)
                    && (proc.tgid != pid || proc.thread_group.members() == 1)
                {
                    let mm_sole_owner = Arc::strong_count(&proc.mm) == 1;
                    if proc.memory_space == 0 || mm_sole_owner {
                        proc.state = ProcessState::Terminated;
                        let reaped_pid = proc.pid;
                        let reaped_generation = proc.generation;
                        let tgid = proc.tgid;
                        let ipc_ns_id = proc.ipc_ns.id();
                        let cpuset_id = proc.cpuset_id;
                        let group = Arc::clone(&proc.thread_group);
                        begin_reaping_identity(reaped_pid, tgid);
                        drop(proc);
                        let detached = slot.take().expect("zombie slot occupied under write lock");
                        note_process_table_remove_locked();
                        Some((
                            detached,
                            false,
                            reaped_pid,
                            reaped_generation,
                            tgid,
                            ipc_ns_id,
                            cpuset_id,
                            group,
                        ))
                    } else {
                        need_shared_scan = true;
                        shared_memory_space = proc.memory_space;
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let result = if fast_result.is_some() || !need_shared_scan {
            fast_result
        } else {
            // Phase 1b (CLONE_VM shared address space): check if any other non-Terminated
            // process in PROCESS_TABLE still references `shared_memory_space`.
            let keep_address_space = table.iter().enumerate().any(|(idx, other_slot)| {
                if idx == pid {
                    return false;
                }
                if let Some(other_proc_arc) = other_slot {
                    let other = other_proc_arc.lock();
                    other.memory_space == shared_memory_space
                        && other.state != ProcessState::Terminated
                } else {
                    false
                }
            });

            // Phase 1c: Detach the Arc<OwnerCpuMutex<Process>> from the table and mark Terminated.
            if let Some(slot) = table.get_mut(pid) {
                if let Some(process) = slot.take() {
                    let mut proc = process.lock();
                    if proc.state == ProcessState::Zombie
                        && proc.teardown_done.load(Ordering::Acquire)
                    {
                        proc.state = ProcessState::Terminated;
                        let reaped_pid = proc.pid;
                        let reaped_generation = proc.generation;
                        let tgid = proc.tgid;
                        let ipc_ns_id = proc.ipc_ns.id();
                        let cpuset_id = proc.cpuset_id;
                        let group = Arc::clone(&proc.thread_group);
                        begin_reaping_identity(reaped_pid, tgid);
                        drop(proc);
                        note_process_table_remove_locked();
                        Some((
                            process,
                            keep_address_space,
                            reaped_pid,
                            reaped_generation,
                            tgid,
                            ipc_ns_id,
                            cpuset_id,
                            group,
                        ))
                    } else {
                        drop(proc);
                        *slot = Some(process);
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };
        // GAP-5 slice 4 G1: membership follows the table slot. When the last
        // non-leader leaves a group whose leader is already a torn-down zombie,
        // this removal is what makes the group reportable to its parent.
        let group_report = result
            .as_ref()
            .and_then(|(_, _, reaped_pid, _, tgid, _, _, group)| {
                let remaining = group.leave_locked();
                if *tgid == *reaped_pid || remaining != 1 {
                    return None;
                }
                claim_group_exit_report_locked(&table, *tgid, group)
            });
        let retired = result
            .as_ref()
            .and_then(|_| reclaim_empty_process_table(&mut table));
        (result.map(|info| (info, group_report)), retired)
    };
    // PROCESS_TABLE lock is released here.
    drop(retired_process_table);

    // Phase 2: Free resources and run cross-subsystem cleanup WITHOUT holding PROCESS_TABLE.
    if let Some((
        (
            process,
            keep_address_space,
            reaped_pid,
            reaped_generation,
            tgid,
            ipc_ns_id,
            cpuset_id,
            group,
        ),
        group_report,
    )) = reap_info
    {
        let report_group = group_report.map(|_| Arc::clone(&group));
        // Free kernel-internal resources (stack, mmap, fd_table, address space).
        // This is safe because the Arc we hold is the only remaining reference —
        // the table slot was cleared in Phase 1c.
        // R154-3 / N3.6 FIX: Extract fd_table, dying address space, and region
        // pins under lock, then tear down page tables (with cond_resched) and
        // run FileOps destructors OUTSIDE the Process lock while retaining the
        // small empty `AdmittedMap` shell for PCB recycling.
        let teardown = {
            let mut proc = process.lock();
            free_process_resources(&mut proc, keep_address_space)
        };
        // Process lock is released; tear down page tables preemptibly, release
        // region pins, and run FileOps destructors while PID/TGID pins are held.
        let fds_to_drop = teardown.finish_returning_fd_shell(true);

        // Cross-subsystem cleanup: IPC endpoint teardown + futex waiter cleanup.
        // These callbacks may re-lock PROCESS_TABLE (e.g., thread_group_size(),
        // get_process()) which is safe now since we no longer hold it.
        // R180-5: generation rides with the reaped PID (same identity contract as
        // RF178-33 scheduler cleanup) so a recycled successor is never targeted.
        notify_ipc_process_cleanup(reaped_pid, tgid, ipc_ns_id, reaped_generation);

        // E.5 Cpuset: decrement task count when process exits
        notify_cpuset_task_left(cpuset_id);

        // RF178-33 / P1-B: pass generation so a recycled PID's live queue entry
        // is never removed by the reaper of the previous occupant.
        notify_scheduler_process_removed(reaped_pid, reaped_generation);
        // RF180-3: all PID-only subsystem state for this task has been drained.
        // Release the PID, and release the TGID only after no old-group table
        // member or concurrent Phase-2 reaper remains. Kernel-stack RCU lag is
        // independently guarded by create_process's AlreadyMapped retry path.
        finish_reaping_identity(reaped_pid, tgid, &group);
        if reaped_pid == tgid {
            // Wake edge-triggered or EPOLLHUP pidfd waiters on zombie -> reaped transition.
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::PidFd(tgid as u64));
        }
        // If this exiting process had parked recycled child PCBs or subsystem
        // caches (e.g. recycled pipe buffers) charged to its own `HeapOwner`,
        // drain them now so the owner's retained charges and `Arc<HeapOwner>`
        // references drop immediately on exit.
        let exiting_owner_key = Arc::as_ptr(&group.heap_owner) as usize;
        if Arc::strong_count(&group.heap_owner) > 1 {
            drain_recycled_pcbs_for_owner(exiting_owner_key);
            mm::heap_admission::drain_owner_caches(exiting_owner_key);
        }
        drop(group);
        try_recycle_reaped_pcb(process, fds_to_drop);
        klog!(Info, "Cleaned up zombie process {}", reaped_pid);

        // GAP-5 slice 4 G1: report the group only after this thread is fully
        // gone, so the parent's reap of the leader never overlaps it.
        if let (Some(parent_pid), Some(group)) = (group_report, report_group) {
            notify_parent_of_group_exit(parent_pid, tgid, &group, false);
        }
    }
}

/// Clean up a process that was created by `create_process()` but never scheduled.
///
/// # Pre-scheduler Child Contract (H.0.9)
///
/// This function is for **error-path cleanup only** — when `sys_clone()` or
/// `enforce_lsm_task_fork()` creates a child via `create_process()` but encounters
/// an error before its reserved scheduler admission is committed.
///
/// Unlike the `terminate_process()` + `cleanup_zombie()` pair, this function
/// performs **only kernel-internal resource teardown** and PID namespace detachment.
/// It deliberately skips cross-subsystem callbacks that assume full initialization:
///
/// - **No cgroup detach** — `create_process()` does not call `cgroup.attach_task()`
///   for ppid != 0; that is done later in `fork_inner()`. Detaching an unattached
///   task causes `fetch_sub` underflow on cgroup task counters.
///
/// - **Conditional cpuset task_left** — `create_process()` joins kernel-created
///   tasks (`ppid == 0`) immediately, while ordinary children are joined later by
///   `fork_inner()`. Rollback records that distinction under the PCB lock and only
///   decrements the cpuset counter for the former.
///
/// - **No IPC cleanup** — the child never registered IPC endpoints.
///
/// - **No scheduler removal** — the child was never added to any run queue.
///
/// # Arguments
///
/// * `pid` - The PID of the pre-scheduler child to clean up
///
/// # Panics (debug)
///
/// Panics if called on the currently-executing process (self-cleanup is UAF).
///
/// # Callers (audited H.0.9)
///
/// - `enforce_lsm_task_fork()` — LSM hook denied the fork
/// - `sys_clone()` error paths (7 sites) — seccomp installing, frame unavailable,
///   invalid TLS, copy_to_user failure
pub fn cleanup_unscheduled_process(pid: ProcessId) {
    debug_assert!(
        current_pid() != Some(pid),
        "cleanup_unscheduled_process called on self (pid={}) — self-cleanup causes UAF",
        pid
    );

    // Phase 1: Detach from PROCESS_TABLE under lock, capturing info for Phase 2.
    let (cleanup_info, retired_process_table) = {
        let mut table = PROCESS_TABLE.lock();

        let result = if let Some(slot) = table.get_mut(pid) {
            if let Some(process) = slot.take() {
                note_process_table_remove_locked();
                let mut proc = process.lock();
                proc.state = ProcessState::Terminated;
                // GAP-5 slice 4 G1: membership follows the table slot. A
                // never-run thread leaves a group whose creator is still alive,
                // so its removal can never be the group's last-member report.
                let remaining = proc.thread_group.leave_locked();
                debug_assert!(
                    proc.tgid == pid || remaining >= 1,
                    "GAP-5 G1: rolled-back thread emptied its group"
                );
                // GAP-5 G8: a task that never ran leaves the live set here.
                if core::mem::take(&mut proc.group_live) {
                    let _ = proc.thread_group.leave_live();
                }

                let memory_space = proc.memory_space;
                // RF180-19 defense-in-depth: this is an error/OOM rollback path.
                // The detached, never-scheduled PCB will never need namespace
                // visibility again, so transfer its already-owned chain instead
                // of allocating a clone while the system may be out of memory.
                let pid_ns_chain = core::mem::replace(
                    &mut proc.pid_ns_chain,
                    AdmittedVec::new(HeapClass::CoreProcess),
                );
                let watchdog_handle = proc.watchdog_handle.take();
                let joined_cpuset = proc.ppid == 0;
                let cpuset_id = proc.cpuset_id;

                // Determine whether another live process shares this address space.
                // If memory_space was already zeroed by the caller (to prevent
                // freeing a shared CLONE_VM address space), keep_address_space is
                // irrelevant since free_process_resources won't touch it.
                let keep_address_space = if memory_space == 0 || Arc::strong_count(&proc.mm) == 1 {
                    false
                } else {
                    table.iter().enumerate().any(|(idx, other_slot)| {
                        if idx == pid {
                            return false;
                        }
                        if let Some(other_arc) = other_slot {
                            let other = other_arc.lock();
                            other.memory_space == memory_space
                                && other.state != ProcessState::Terminated
                        } else {
                            false
                        }
                    })
                };

                drop(proc);
                Some((
                    process,
                    keep_address_space,
                    pid_ns_chain,
                    watchdog_handle,
                    joined_cpuset,
                    cpuset_id,
                ))
            } else {
                None
            }
        } else {
            None
        };
        let retired = result
            .as_ref()
            .and_then(|_| reclaim_empty_process_table(&mut table));
        (result, retired)
    };
    // PROCESS_TABLE lock released here.
    drop(retired_process_table);

    // Phase 2: Free resources without cross-subsystem callbacks.
    if let Some((
        process,
        keep_address_space,
        pid_ns_chain,
        watchdog_handle,
        joined_cpuset,
        cpuset_id,
    )) = cleanup_info
    {
        // G.1 Observability: Unregister watchdog before releasing other resources.
        if let Some(handle) = watchdog_handle {
            if unregister_watchdog(&handle).is_err() {
                debug_assert!(false, "reaped process carried a stale watchdog handle");
            }
        }

        // Free kernel-internal resources (stack, mmap, fd_table, address space).
        // R154-3 / N3.6 FIX: Extract fd_table + address space under lock, tear down outside.
        let teardown = {
            let mut proc = process.lock();
            free_process_resources(&mut proc, keep_address_space)
        };
        teardown.finish(false);

        // F.1 PID Namespace: Detach from all namespaces.
        crate::pid_namespace::detach_pid_chain(&pid_ns_chain, pid);

        if joined_cpuset {
            notify_cpuset_task_left(cpuset_id);
        }

        // NOTE: No IPC cleanup, cgroup detach, or scheduler removal — none of
        // those subsystems were joined. Cpuset rollback is conditional above.

        klog!(Info, "Cleaned up unscheduled process {}", pid);
    }
}

/// Drop `proc`'s ownership of `files`. GAP-5 slice 3 step 2: only the last
/// task holding the table closes its descriptors and returns the charge;
/// earlier owners leave both to their siblings. Decided under the table lock,
/// so exactly one owner tears down. The extracted descriptors must be dropped
/// after the caller releases the PCB lock (R154-3: socket destructors can lock
/// other PCBs).
fn release_files_owner_locked(
    proc: &Process,
    files: &Arc<FilesTable>,
) -> AdmittedMap<i32, FileDescriptor> {
    let mut files = files.lock();
    if !files.release_owner() {
        return AdmittedMap::new(HeapClass::CoreProcess);
    }
    let fd_count = files.fd_table.len();
    let extracted_fds = core::mem::replace(
        &mut files.fd_table,
        AdmittedMap::new(HeapClass::CoreProcess),
    );
    files.cloexec_fds.clear();

    // U.S3-B FIX: decrement each extracted fd's cap (revoke at 0) BEFORE the
    // PCB is torn down. Load-bearing for CLONE_THREAD: the cap_table Arc is
    // SHARED with surviving siblings, so a thread that exits without paying
    // back its per-fd refcounts (bumped at the CLONE_FILES install, U.S3-A3)
    // would strand every shared cap above 0 forever — the siblings' last
    // close could then never revoke (permanent slot leak → TableFull DoS).
    // For a non-shared table this is a harmless pre-drop of entries the table
    // teardown would free anyway. Leaf-safe under the Process lock; the
    // descriptor Boxes themselves still drop OUTSIDE the lock (R154-3).
    for desc in extracted_fds.values() {
        decrement_fd_cap(&proc.cap_table, desc.as_ref());
    }

    // J2-7: uncharge the per-cgroup FD budget. The charge is owned by the fd table
    // and booked to `files.charge_cgroup`; only its last owner reaches this point
    // (GAP-5 slice 3), so it is UNGATED by keep_address_space/mm_shared (unlike
    // the memory uncharge above). Uncharge
    // exactly the running charged count — authoritative, and may differ from
    // fd_count for a clone-error child that copied fds but failed before the
    // batch charge (fds_charged_count == 0 there → uncharge nothing). Idempotent:
    // zero after, so a second teardown call uncharges nothing.
    debug_assert_eq!(
        files.charge_cgroup, proc.cgroup_id,
        "GAP-5: fd charge owner diverged from cgroup membership"
    );
    let total_fd_charges = files.total_fd_charge_count();
    if total_fd_charges > 0 {
        crate::cgroup::uncharge_fds(files.charge_cgroup, total_fd_charges);
    }
    files.fds_charged_count = 0;
    files.fd_reservations_charged_count = 0;
    files.fd_reservations.fill(0);
    files.fd_cloexec_reservations.fill(0);
    drop(files);
    // R104-2 FIX: Gate all resource-cleanup diagnostics behind debug_assertions
    // to prevent leaking fd count, page table root addresses, and PID in release.
    if fd_count > 0 {
        kprintln!(
            "  Closed {} file descriptors for process {}",
            fd_count,
            proc.pid
        );
    }
    extracted_fds
}

/// 释放进程持有的内核资源
///
/// - 释放 per-process 内核栈（取消映射并归还物理帧）
/// - 清理 mmap 区域跟踪信息
/// - 如果进程拥有独立页表（memory_space != 0），直接遍历该页表：
///   * 仅处理用户空间 PML4 条目 0-255
///   * 对叶子页减少 COW 引用计数并在归零时释放物理帧
///   * 递归释放中间页表帧，最后释放 PML4 帧本身
///
/// 恒等映射 0-4GB 允许将物理地址当作虚拟地址解引用。
///
/// # 当前限制
///
/// - **HUGE_PAGE**: 用户空间应仅使用 4KB 页面。若存在 2MB/1GB 大页映射，
///   当前实现会跳过以避免 buddy allocator 损坏。
///
/// # Arguments
///
/// * `proc` - 进程引用
/// * `keep_address_space` - R24-1 fix: 如果为 true，不释放地址空间（其他线程仍在使用）
/// N3.6: Resources detached from a dying `Process` under `proc.lock()` whose
/// heavy teardown (page-table walk, region pin release, and FileOps drop)
/// runs strictly AFTER `proc.lock()` and `proc.mm.lock()` are released.
struct DeferredProcessTeardown {
    owner_tgid: ProcessId,
    fds: AdmittedMap<i32, FileDescriptor>,
    memory_space: usize,
    user_memory_space: usize,
    shared_regions: Option<AdmittedMap<usize, Arc<crate::SharedAnonRegion>>>,
    file_regions: Option<AdmittedMap<usize, FileMmapRegion>>,
    exe_path: Option<Arc<ExePathEntry>>,
}

impl DeferredProcessTeardown {
    fn finish(self, allow_preempt: bool) {
        drop(self.finish_returning_fd_shell(allow_preempt));
    }

    fn finish_returning_fd_shell(
        mut self,
        allow_preempt: bool,
    ) -> AdmittedMap<i32, FileDescriptor> {
        if self.memory_space != 0 || self.user_memory_space != 0 {
            if allow_preempt {
                free_address_space_with_kpti_preemptible(self.memory_space, self.user_memory_space);
            } else {
                free_address_space_with_kpti(self.memory_space, self.user_memory_space);
            }
        }
        // Drop shared/file regions only after all address-space leaves have been
        // detached so each region pin outlives every PTE release.
        drop(self.shared_regions);
        drop(self.file_regions);
        drop(self.exe_path);
        // N4.2: Detach any epoll watches owned by this exiting thread group
        // before dropping its final FD table (strictly outside Process lock).
        if !self.fds.is_empty() && crate::epoll::has_active_instances() {
            for desc in self.fds.values() {
                let arm = desc.poll_arm();
                if let Some(wk) = arm.wait_key() {
                    crate::epoll::detach_watches_for_closed_fd(
                        self.owner_tgid,
                        wk,
                        arm.is_write_end(),
                    );
                }
            }
        }
        // R154-3: run FileOps destructors outside the Process lock, returning
        // the now-empty `AdmittedMap` shell for optional PCB recycle reuse.
        self.fds.clear_retaining_capacity();
        self.fds
    }
}

fn free_process_resources(proc: &mut Process, keep_address_space: bool) -> DeferredProcessTeardown {
    // D3-ARC-MM-SHARED: Lock the shared MmState to access mmap/brk metadata.
    // For shared MmState (CLONE_VM), Arc::strong_count > 1 means other tasks
    // still reference this mm — non-last exit must NOT uncharge cgroup memory.
    let mm_shared = Arc::strong_count(&proc.mm) > 1;
    let mut mm = proc.mm.lock();
    let mut shared_regions_to_drop = None;
    let mut file_regions_to_drop = None;

    let region_count = mm.mmap_regions.len();
    // R123-5 FIX: Mask low-bit flags (PENDING/PROT_NONE) before summing,
    // so diagnostic logs reflect actual region lengths, not inflated values.
    let total_size: usize = mm
        .mmap_regions
        .values()
        .map(|&v| crate::syscall::mmap_region_len(v))
        .sum();

    // 释放 per-process 内核栈
    if proc.kernel_stack.as_u64() != 0 {
        let permit = proc
            .kernel_stack_rcu
            .take()
            .expect("live kernel stack missing RCU reclaim permit");
        let phys = proc
            .kernel_stack_phys
            .take()
            .expect("live kernel stack missing physical block identity");
        free_kernel_stack(proc.pid, proc.kernel_stack, phys, permit);
        proc.kernel_stack = VirtAddr::new(0);
        proc.kernel_stack_top = VirtAddr::new(0);
    }

    // R124-1 FIX: Uncharge cgroup memory for all charged mmap regions BEFORE
    // clearing the bookkeeping. Without this, process exit permanently leaks
    // cgroup memory_current, eventually blocking all allocations in the cgroup
    // (user-triggerable container DoS).
    //
    // D3-ARC-MM-SHARED: Under shared MmState, only the last task holding the
    // Arc performs uncharge (mm_shared == false). Non-last exits skip uncharge
    // to prevent double-uncharge / memory.max bypass.
    //
    // Guard conditions:
    //   - !keep_address_space: When the address space is shared by threads
    //     (CLONE_VM), only the last thread to exit (keep_address_space=false)
    //     performs uncharge. This prevents double-uncharge of inherited entries.
    //   - !mm_shared: Only the last MmState holder uncharges.
    //   - proc.memory_space != 0: Clone error paths zero memory_space before
    //     calling cleanup_unscheduled_process(). Those children inherited a
    //     snapshot of the parent's mmap_regions but never owned the charges;
    //     uncharging here would corrupt the parent's cgroup accounting.
    //
    // Skip PROT_NONE reservations: they never allocated physical frames or
    // charged cgroup memory (R123-1 invariant INV-MM-PROT-NONE).
    if !keep_address_space && !mm_shared && proc.memory_space != 0 {
        let cgroup_id = proc.cgroup_id;
        // Detach shared-region metadata now, but defer dropping the Arcs until
        // after page-table teardown below.  The region pin must outlive every
        // PTE release so a final refcount decision cannot free a mapped frame.
        shared_regions_to_drop = Some(core::mem::replace(
            &mut mm.shared_regions,
            mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
        ));
        file_regions_to_drop = Some(core::mem::replace(
            &mut mm.file_regions,
            mm::AdmittedMap::new(mm::HeapClass::CoreProcess),
        ));
        let mut total_uncharge: u64 = 0;
        for (_base, len_with_flags) in mm.mmap_regions.iter() {
            // R172-22: annotate value type (opaque iter() + Borrow-generic map).
            let len_with_flags: &crate::syscall::MmapEntry = len_with_flags;
            if len_with_flags.is_prot_none() || len_with_flags.is_shared() {
                continue;
            }
            let len = crate::syscall::mmap_region_len(*len_with_flags) as u64;
            total_uncharge = total_uncharge.saturating_add(len);
        }

        // R127-3 FIX: Uncharge brk heap allocations from cgroup as well.
        let heap_bytes = {
            const PAGE_SIZE: usize = 0x1000;
            let brk_aligned = (mm.brk + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
            let brk_start_aligned = (mm.brk_start + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
            brk_aligned.saturating_sub(brk_start_aligned) as u64
        };
        total_uncharge = total_uncharge.saturating_add(heap_bytes);

        // R137-1 FIX: Uncharge ELF loader allocations (PT_LOAD segments + user stack).
        let elf_bytes = mm.elf_charged_bytes;
        if elf_bytes > 0 {
            total_uncharge = total_uncharge.saturating_add(elf_bytes);
            mm.elf_charged_bytes = 0;
        }

        // J2-9 FIX: Uncharge the page-table-frame kmem (PT/PD/PDPT frames charged
        // by sys_mmap). The intermediate tables are freed below by
        // free_page_table_level at last-AS teardown, so the charge is released
        // here under the SAME gate as the mmap/heap/elf uncharge: only the last
        // task holding this MmState (!keep_address_space && !mm_shared) uncharges,
        // exactly once. The non-last CLONE_VM exit (the else-if below) is a pt
        // no-op — surviving siblings still own the shared page-table frames.
        //
        // R171-CG1x0 FIX (M2-1 SLICE-0): by INVARIANT I' this single wholesale
        // uncharge of `pt_charged_bytes` (== pt_inherited_bytes + |ledger|*0x1000)
        // drains BOTH lanes at once — the per-frame munmap path only ever touched
        // the ledger lane (and already decremented pt_charged_bytes for it), so this
        // neither double-uncharges nor strands. The never-ledgered ELF/brk/KPTI
        // frames that free_page_table_level reclaims are correctly NOT uncharged
        // (they were never charged). Reset all three fields so a reused physical
        // frame in the next process can never collide with a stale ledger entry.
        let pt_bytes = mm.pt_charged_bytes;
        if pt_bytes > 0 {
            total_uncharge = total_uncharge.saturating_add(pt_bytes);
            mm.pt_charged_bytes = 0;
        }
        if total_uncharge > 0 {
            crate::cgroup::uncharge_memory(cgroup_id, total_uncharge);
        }
        mm.pt_charged_frames.clear();
        mm.shared_fault_pt_frames.clear();
        mm.lazy_anon_resident_bytes = 0;
        mm.locked_vm_bytes = 0;
        mm.mlockall_flags = 0;
        mm.membarrier_state = 0;
        mm.pt_inherited_bytes = 0;
        mm.pt_ledger_authoritative = true;
    } else if (keep_address_space || mm_shared) && proc.memory_space != 0 {
        // Non-last CLONE_VM exit keeps the shared address space and MmState.
        // Do NOT uncharge — pages remain mapped in the shared page tables.
        // R162-16 FIX: Do NOT zero vm_charged_bytes on shared MmState —
        // surviving siblings still own those charges. The field is a running
        // counter used by compute_cgroup_charged_bytes() for diagnostics.
    }

    // 清理 mmap 区域跟踪 (only clear if we are the last holder)
    if !mm_shared {
        mm.mmap_regions.clear();
        mm.reset_lazy_anon_cache_empty();
    }
    drop(mm);

    // R154-3 FIX: Extract fd_table entries WITHOUT dropping them here.
    // Socket destructors (close → wake_all) can lock other Process PCBs,
    // causing lock inversion if we drop while holding the caller's Process lock.
    // The extracted fds are returned; the caller drops them AFTER releasing the lock.
    // GAP-5 slice 3: the whole teardown runs under the fd-table lock (leaf
    // under this PCB lock); the extracted descriptors still drop outside both.
    // A repeated teardown of this task releases nothing a second time.
    let extracted_fds = if core::mem::replace(&mut proc.files_released, true) {
        AdmittedMap::new(HeapClass::CoreProcess)
    } else {
        let files = Arc::clone(&proc.files);
        release_files_owner_locked(proc, &files)
    };

    // 如果进程拥有独立的页表（memory_space != 0），提取后在释放 proc.lock() 之外再回收
    // R24-1 fix: 检查是否有其他线程共享地址空间，只有在无共享引用时才释放
    // 如果该线程是最后持有者（keep_address_space 为 false），也要释放地址空间避免泄漏
    let mut deferred_memory_space = 0usize;
    let mut deferred_user_memory_space = 0usize;
    if proc.memory_space != 0 {
        if keep_address_space {
            // 线程或被共享的地址空间不释放，只清零引用
            if !proc.is_thread {
                kprintln!(
                    "  Deferred address space release for process {} (shared by other threads)",
                    proc.pid
                );
            }
            proc.memory_space = 0;
            proc.user_memory_space = 0;
        } else {
            // H.3 KPTI / N3.6: Detach roots from the PCB under lock, then free
            // page tables after dropping proc.lock() so long address-space walks
            // never hold the PCB spinlock and can call cond_resched() safely.
            deferred_memory_space = proc.memory_space;
            deferred_user_memory_space = proc.user_memory_space;
            proc.memory_space = 0;
            proc.user_memory_space = 0;

            #[cfg(debug_assertions)]
            let _saved_root = deferred_memory_space;
            kprintln!(
                "  Releasing page table hierarchy for process {} (root=0x{:x})",
                proc.pid,
                _saved_root
            );
        }
    }

    // R114-1 FIX: IPC endpoint cleanup and cpuset task accounting are now performed
    // by `cleanup_zombie()` AFTER releasing PROCESS_TABLE, to avoid deadlocks from
    // callbacks that re-lock PROCESS_TABLE (e.g., futex cleanup → thread_group_size()).

    if region_count > 0 {
        // R104-2 FIX: Gate diagnostic println behind debug_assertions.
        kprintln!(
            "  Cleared {} mmap regions ({} KB) for process {}",
            region_count,
            total_size / 1024,
            proc.pid
        );
    }

    // R154-3 / N3.6 FIX: Return detached page tables, region pins, and fd_table
    // so caller runs teardown strictly OUTSIDE the Process lock.
    DeferredProcessTeardown {
        owner_tgid: proc.tgid,
        fds: extracted_fds,
        memory_space: deferred_memory_space,
        user_memory_space: deferred_user_memory_space,
        shared_regions: shared_regions_to_drop,
        file_regions: file_regions_to_drop,
        exe_path: proc.exe_path.take(),
    }
}

/// 释放指定进程的内核栈
///
/// 取消内核栈页面的映射并归还物理帧。守护页从未映射故无需处理。
///
/// # Arguments
///
/// * `pid` - 进程 ID（用于日志）
/// * `stack_base` - 内核栈底地址
///
/// # Safety Notes
///
/// SMP 下可能存在其他 CPU 仍在引用该栈（例如其正在进行上下文切换）。
/// 因此，实际的取消映射与物理帧归还通过 `call_rcu()` 延迟到 RCU grace period
/// 之后执行，以确保所有 CPU 都已进入过 quiescent state。
///
/// 如果当前 CPU 正在使用该栈，则仍跳过释放以避免自踩栈导致崩溃。
fn reclaim_kernel_stack(args: [usize; 2]) {
    let pid = args[0];
    let expected_phys: PhysFrame<Size4KiB> =
        PhysFrame::from_start_address(PhysAddr::new(args[1] as u64))
            .unwrap_or_else(|_| panic!("RCU: unaligned kernel-stack physical identity"));
    let (stack_base, _) = kernel_stack_slot(pid)
        .unwrap_or_else(|_| panic!("RCU: invalid PID in kernel-stack callback"));

    // Prevalidate every leaf against the immutable original buddy-block
    // identity before mutating any PTE, then clear all KSTACK_PAGES leaves in
    // one batched PT walk without redundant per-page invlpg (C3 defers the
    // broadcast TLB shootdown to the flush batch). A mismatch is quarantined.
    let reclaim_ready = unsafe {
        page_table::with_kernel_manager(VirtAddr::new(0), |mgr| {
            match mgr.verify_and_unmap_contiguous_4k_no_flush(
                Page::containing_address(stack_base),
                expected_phys,
                KSTACK_PAGES,
            ) {
                page_table::ContiguousUnmapOutcome::Verified => true,
                page_table::ContiguousUnmapOutcome::PrecheckFailed => false,
                page_table::ContiguousUnmapOutcome::PartialMismatch { cleared, .. } => {
                    // Kernel-stack mappings are shared through many distinct CR3 roots.
                    // A partial failure quarantines the stack below, so its cleared
                    // leaves are broadcast here.
                    if cleared != 0 {
                        mm::flush_all_address_spaces();
                    }
                    false
                }
            }
        })
    };

    if !reclaim_ready {
        kprintln!(
            "  CRITICAL: quarantining unverifiable kernel-stack reclaim for PID {}",
            pid
        );
        crate::rcu::quarantine_running_stack_callback(pid);
        return;
    }

    // C3 (#90): the leaves are cleared but no CPU has been flushed. The batch
    // keeps the block allocated and this PID's slot occupied until one
    // broadcast has covered this stack and its batch mates; only then does it
    // return the block and release the slot (or quarantine it, if the buddy
    // allocator rejects the block).
    crate::kstack_flush::defer_reclaimed_stack(pid, expected_phys.start_address().as_u64());
}

pub fn free_kernel_stack(
    pid: ProcessId,
    stack_base: VirtAddr,
    stack_phys: PhysFrame<Size4KiB>,
    reclaim_permit: crate::rcu::RcuCallbackPermit,
) {
    use core::arch::asm;

    let stack_base_u64 = stack_base.as_u64();
    if kernel_stack_slot(pid)
        .map(|(expected, _)| expected != stack_base)
        .unwrap_or(true)
    {
        kprintln!(
            "  CRITICAL: quarantining invalid kernel-stack teardown identity for PID {}",
            pid
        );
        core::mem::forget(reclaim_permit);
        return;
    }

    // 【关键修复】检查当前 CPU 是否正在使用该栈
    let current_rsp: u64;
    unsafe {
        asm!("mov {}, rsp", out(reg) current_rsp, options(nomem, preserves_flags));
    }

    let stack_bottom = stack_base_u64;
    let stack_top = stack_bottom + (KSTACK_PAGES as u64 * PAGE_SIZE);

    if current_rsp >= stack_bottom && current_rsp < stack_top {
        // 当前 CPU 正在使用此栈，不能释放（会导致自踩栈崩溃）
        // 这种情况不应该发生（进程应在不同栈上清理自己的栈），但防御性编程
        // R104-2 FIX: Gate to prevent leaking kernel RSP in release builds.
        kprintln!(
            "  CRITICAL: quarantining kernel stack for PID {} (in use by current CPU, RSP=0x{:x})",
            pid,
            current_rsp
        );
        // Releasing this dedicated permit would allow PID reuse while its old
        // stack remains mapped. Keep both resources quarantined fail-closed.
        core::mem::forget(reclaim_permit);
        return;
    }

    // R180-12: permit consumption makes enqueue infallible after teardown's
    // point of no return. Function pointer + two words fit in the static slot.
    crate::rcu::call_rcu_stack(
        reclaim_permit,
        pid,
        reclaim_kernel_stack,
        [pid, stack_phys.start_address().as_u64() as usize],
    );
}

const AS_FREE_BATCH_CAPACITY: usize = 64;

/// Stack-inline batch buffer for address-space frame teardown.
///
/// Accumulates leaf and intermediate page-table frames without heap allocation
/// and returns them in batched PCP/buddy holds via `free_physical_pages_batch`.
struct AddressSpaceFreeBatch {
    frames: [PhysFrame<Size4KiB>; AS_FREE_BATCH_CAPACITY],
    len: usize,
}

impl AddressSpaceFreeBatch {
    #[inline]
    fn new() -> Self {
        Self {
            frames: [PhysFrame::containing_address(PhysAddr::new(0)); AS_FREE_BATCH_CAPACITY],
            len: 0,
        }
    }

    #[inline]
    fn push_with(
        &mut self,
        frame: PhysFrame<Size4KiB>,
        mut flush: impl FnMut(&[PhysFrame<Size4KiB>]),
    ) {
        if self.len == AS_FREE_BATCH_CAPACITY {
            flush(&self.frames[..self.len]);
            self.len = 0;
        }
        self.frames[self.len] = frame;
        self.len += 1;
    }

    #[inline]
    fn push(&mut self, frame: PhysFrame<Size4KiB>) {
        self.push_with(frame, mm::buddy_allocator::free_physical_pages_batch);
    }

    #[inline]
    unsafe fn push_prezeroed(&mut self, frame: PhysFrame<Size4KiB>) {
        self.push_with(frame, |batch| {
            // SAFETY: caller proved every frame in this batch is exclusively owned,
            // unmapped on all CPUs, and 100% zero-filled across all 4096 bytes.
            unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(batch) };
        });
    }

    #[inline]
    fn finish_with(&mut self, mut flush: impl FnMut(&[PhysFrame<Size4KiB>])) {
        if self.len > 0 {
            flush(&self.frames[..self.len]);
            self.len = 0;
        }
    }

    #[inline]
    fn finish(&mut self) {
        self.finish_with(mm::buddy_allocator::free_physical_pages_batch);
    }

    #[inline]
    unsafe fn finish_prezeroed(&mut self) {
        self.finish_with(|batch| {
            // SAFETY: caller proved every frame in this batch is exclusively owned,
            // unmapped on all CPUs, and 100% zero-filled across all 4096 bytes.
            unsafe { mm::buddy_allocator::free_prezeroed_pages_batch(batch) };
        });
    }
}

/// 释放独立用户地址空间（PML4 物理地址）
///
/// - 仅遍历用户空间映射 (PML4[0..255])
/// - 使用 COW 引用计数安全地释放叶子页（数据页走完整 4 KiB 归零路径）
/// - 遍历过程中就地清空每个非零页表项，使中间页表与 PML4 帧在释放前已 100% 归零，
///   通过 `free_prezeroed_pages_batch` 直接回收至 per-CPU PCP 复用池
/// - 最后释放 PML4 帧本身
///
/// 调用者必须确保该地址空间不再被任何 CPU 使用。
pub fn free_address_space(memory_space: usize) {
    free_address_space_with_kpti(memory_space, 0);
}

/// Tear down an independent user address space and its optional KPTI user PML4
/// in a single batched PCP release (non-preemptible fail-closed default for
/// error/rollback paths that may still hold locks or global admission guards).
///
/// Preserves H.3 KPTI ordering: the KPTI user PML4 root is detached and cleared
/// BEFORE recursing into the kernel PML4's user-half sub-tables.
pub(crate) fn free_address_space_with_kpti(memory_space: usize, user_memory_space: usize) {
    free_address_space_with_kpti_inner(memory_space, user_memory_space, false);
}

/// N3.6: Preemptible variant of `free_address_space_with_kpti` for callers that
/// hold ZERO spinlocks and ZERO global admission guards (e.g. `TransientPeakGuard`).
/// Calls `cond_resched()` after tearing down each 2 MiB PT subtree so exiting or
/// exec'ing large address spaces never starve runnable tasks on this CPU.
pub(crate) fn free_address_space_with_kpti_preemptible(
    memory_space: usize,
    user_memory_space: usize,
) {
    free_address_space_with_kpti_inner(memory_space, user_memory_space, true);
}

fn free_address_space_with_kpti_inner(
    memory_space: usize,
    user_memory_space: usize,
    allow_preempt: bool,
) {
    if memory_space == 0 && user_memory_space == 0 {
        return;
    }

    unsafe {
        let mut data_batch = AddressSpaceFreeBatch::new();
        let mut pt_batch = AddressSpaceFreeBatch::new();

        // H.3 KPTI: detach/clear user PML4 before touching kernel sub-tables.
        if user_memory_space != 0 {
            let (kpti_root, private_island_pdpt) =
                crate::fork::detach_and_zero_kpti_user_pml4(user_memory_space);
            if let Some(root) = kpti_root {
                pt_batch.push_prezeroed(root);
            }
            if let Some(pdpt) = private_island_pdpt {
                data_batch.push(pdpt);
            }
        }

        if memory_space != 0 {
            let zone0 = mm::memory::cow_zone0_snapshot();
            let root_frame: PhysFrame<Size4KiB> =
                PhysFrame::containing_address(PhysAddr::new(memory_space as u64));
            let root_table = phys_to_virt_table(root_frame.start_address());

            // 只遍历并清空用户空间映射 (PML4 index 0-255)，内核高半区 (256-511) 共享无需递归释放
            free_page_table_level(
                root_table,
                4,
                &mut data_batch,
                &mut pt_batch,
                zone0,
                allow_preempt,
            );

            // Sparse-clear shared kernel high-half pointers (PML4[256..512]) so the
            // root PML4 frame is provably 100% zeroed before pre-zeroed PCP return.
            let root_raw = &mut *(root_table as *mut PageTable).cast::<[u64; 512]>();
            let mut base_idx = 256usize;
            while base_idx < 512 {
                let w0 = root_raw[base_idx];
                let w1 = root_raw[base_idx + 1];
                let w2 = root_raw[base_idx + 2];
                let w3 = root_raw[base_idx + 3];
                let w4 = root_raw[base_idx + 4];
                let w5 = root_raw[base_idx + 5];
                let w6 = root_raw[base_idx + 6];
                let w7 = root_raw[base_idx + 7];
                if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) != 0 {
                    if w0 != 0 {
                        root_raw[base_idx] = 0;
                    }
                    if w1 != 0 {
                        root_raw[base_idx + 1] = 0;
                    }
                    if w2 != 0 {
                        root_raw[base_idx + 2] = 0;
                    }
                    if w3 != 0 {
                        root_raw[base_idx + 3] = 0;
                    }
                    if w4 != 0 {
                        root_raw[base_idx + 4] = 0;
                    }
                    if w5 != 0 {
                        root_raw[base_idx + 5] = 0;
                    }
                    if w6 != 0 {
                        root_raw[base_idx + 6] = 0;
                    }
                    if w7 != 0 {
                        root_raw[base_idx + 7] = 0;
                    }
                }
                base_idx += 8;
            }

            // 释放 PML4 帧本身并批量归还物理帧（数据页完整清零，已归零页表帧免冗余清零）
            pt_batch.push_prezeroed(root_frame);
        }

        data_batch.finish();
        pt_batch.finish_prezeroed();
    }
}

/// Specialized leaf-level (PT, level 1) page-table teardown using 8x-u64
/// cache-line zero-skipping, direct raw-u64 PTE inspection, and software
/// prefetching across each cache line's `PAGE_REF_COUNT` slots.
///
/// Clears every non-zero entry unconditionally so the entire 4 KiB PT frame is
/// guaranteed all-zero before returning to `free_prezeroed_pages_batch`.
/// Preserves RF178-31 (skip supervisor identity-map leaves) and R123-1 (free
/// non-present user leaves that still encode a non-zero physical address).
#[inline]
unsafe fn free_leaf_pt(
    table: &mut PageTable,
    data_batch: &mut AddressSpaceFreeBatch,
    zone0: Option<mm::memory::CowZone0Snapshot>,
) {
    const PTE_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
    const PTE_PRESENT_BIT: u64 = 1 << 0;
    const PTE_USER_BIT: u64 = 1 << 2;
    let raw = &mut *(table as *mut PageTable).cast::<[u64; 512]>();

    let mut base_idx = 0usize;
    while base_idx < 512 {
        let w0 = raw[base_idx];
        let w1 = raw[base_idx + 1];
        let w2 = raw[base_idx + 2];
        let w3 = raw[base_idx + 3];
        let w4 = raw[base_idx + 4];
        let w5 = raw[base_idx + 5];
        let w6 = raw[base_idx + 6];
        let w7 = raw[base_idx + 7];
        if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) == 0 {
            base_idx += 8;
            continue;
        }
        let words = [w0, w1, w2, w3, w4, w5, w6, w7];
        let mut phys_line = [0u64; 8];
        let mut phys_len = 0usize;
        for (off, &raw_val) in words.iter().enumerate() {
            if raw_val == 0 {
                continue;
            }
            raw[base_idx + off] = 0;
            if (raw_val & PTE_USER_BIT) == 0 {
                continue;
            }
            let entry_phys = raw_val & PTE_ADDR_MASK;
            if (raw_val & PTE_PRESENT_BIT) != 0 || entry_phys != 0 {
                phys_line[phys_len] = entry_phys;
                phys_len += 1;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(z0) = zone0 {
            for &p in &phys_line[..phys_len] {
                if let Some(slot) = z0.slot_for_phys(p) {
                    core::arch::x86_64::_mm_prefetch(
                        (slot as *const core::sync::atomic::AtomicU32).cast::<i8>(),
                        core::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }
        for &p in &phys_line[..phys_len] {
            free_leaf_frame(PhysAddr::new(p), data_batch, zone0);
        }
        base_idx += 8;
    }
}

/// 递归释放页表层级
///
/// level: 4=PML4, 3=PDPT, 2=PD, 1=PT
///
/// 直接使用 memory_space 的物理地址，通过高半区直映访问页表，避免依赖当前 CR3。
/// 遍历时对 `0..idx_limit` 内每个非零槽位无条件清零，返回后所有 `level < 4`
/// 的整页 4096 字节以及 `level == 4` 的用户半区 `[0..256]` 均严格为 0。
///
/// # Safety
///
/// 调用者必须确保 `table` 指向有效的页表，且页表不再被任何进程使用。
unsafe fn free_page_table_level(
    table: &mut PageTable,
    level: u8,
    data_batch: &mut AddressSpaceFreeBatch,
    pt_batch: &mut AddressSpaceFreeBatch,
    zone0: Option<mm::memory::CowZone0Snapshot>,
    allow_preempt: bool,
) {
    if level == 1 {
        free_leaf_pt(table, data_batch, zone0);
        return;
    }
    // PML4 只处理用户空间条目 (0-255)，其他层级处理全部 512 条目。
    // Fast sparse scan: skip 8 zero 64-bit PTEs (one 64-byte cache line) at a time.
    const _: () = assert!(
        core::mem::size_of::<x86_64::structures::paging::page_table::PageTableEntry>() == 8
    );
    const _: () = assert!(core::mem::size_of::<PageTable>() == 512 * 8);
    const PTE_ADDR_MASK: u64 = 0x000f_ffff_ffff_f000;
    const PTE_PRESENT_BIT: u64 = 1 << 0;
    const PTE_USER_BIT: u64 = 1 << 2;
    const PTE_HUGE_BIT: u64 = 1 << 7;
    let idx_limit = if level == 4 { 256usize } else { 512usize };
    let raw = &mut *(table as *mut PageTable).cast::<[u64; 512]>();

    let mut base_idx = 0usize;
    while base_idx < idx_limit {
        let w0 = raw[base_idx];
        let w1 = raw[base_idx + 1];
        let w2 = raw[base_idx + 2];
        let w3 = raw[base_idx + 3];
        let w4 = raw[base_idx + 4];
        let w5 = raw[base_idx + 5];
        let w6 = raw[base_idx + 6];
        let w7 = raw[base_idx + 7];
        if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) == 0 {
            base_idx += 8;
            continue;
        }
        let words = [w0, w1, w2, w3, w4, w5, w6, w7];
        for (off, &raw_val) in words.iter().enumerate() {
            if raw_val == 0 {
                continue;
            }
            // Clear unconditionally before descending/freeing so every visited
            // non-zero entry is guaranteed zero when this table frame returns
            // to `free_prezeroed_pages_batch`.
            raw[base_idx + off] = 0;

            // RF180-20 FIX: supervisor-only intermediate entries in the user-half
            // are shared kernel tables and never walked or freed.
            if (raw_val & PTE_USER_BIT) == 0 || (raw_val & PTE_PRESENT_BIT) == 0 {
                continue;
            }

            // R192 FIX (LEAD-TEARDOWN-HUGE-1): no path maps a user huge page.
            if (raw_val & PTE_HUGE_BIT) != 0 {
                klog_force!(
                    "[MM] teardown: dropped an unexpected USER huge leaf (level {}); frame not freed",
                    level
                );
                continue;
            }

            let entry_phys = PhysAddr::new(raw_val & PTE_ADDR_MASK);
            let next_table = phys_to_virt_table(entry_phys);
            if level == 2 {
                free_leaf_pt(next_table, data_batch, zone0);
            } else {
                free_page_table_level(
                    next_table,
                    level - 1,
                    data_batch,
                    pt_batch,
                    zone0,
                    allow_preempt,
                );
            }

            // 子页表帧现已 100% 归零，走免清零 PCP 复用批次
            let next_frame: PhysFrame<Size4KiB> = PhysFrame::containing_address(entry_phys);
            pt_batch.push_prezeroed(next_frame);
            // N3.6: Voluntary preemption safepoint after tearing down each
            // 2 MiB PT subtree (level == 2, strictly when caller holds zero
            // spinlocks and zero global admission guards) so exiting large
            // address spaces never starve runnable tasks on this CPU.
            if allow_preempt && level == 2 {
                crate::scheduler_hook::cond_resched();
            }
        }
        base_idx += 8;
    }
}

/// 释放叶子页物理帧
///
/// 使用 COW 引用计数管理：减少引用计数，当计数归零时加入批量释放队列。
/// 对于未被 COW 跟踪的页面（refcount=0），直接加入批量释放队列。
#[inline]
fn free_leaf_frame(
    phys: PhysAddr,
    data_batch: &mut AddressSpaceFreeBatch,
    zone0: Option<mm::memory::CowZone0Snapshot>,
) {
    let phys_usize = phys.as_u64() as usize;

    // RF178-31: one atomic operation decides ownership. An invalid physical
    // address is retained leak-safe instead of being returned to the buddy.
    if PAGE_REF_COUNT
        .release_with_zone0(phys_usize, zone0)
        .should_free_unmapped()
    {
        let frame: PhysFrame<Size4KiB> = PhysFrame::containing_address(phys);
        data_batch.push(frame);
    }
}

/// 将物理地址转换为页表引用（使用高半区直映）
///
/// # Safety
///
/// 调用者必须确保：
/// - 物理地址指向有效的页表
/// - 物理地址在 0-1GB 范围内（高半区直映覆盖的范围）
unsafe fn phys_to_virt_table(phys: PhysAddr) -> &'static mut PageTable {
    let virt = mm::phys_to_virt(phys);
    let ptr = virt.as_mut_ptr::<PageTable>();
    &mut *ptr
}

/// 获取进程统计信息
pub fn get_process_stats() -> ProcessStats {
    let table = PROCESS_TABLE.lock();
    let mut stats = ProcessStats::default();

    // 遍历进程表，跳过 None 值
    for slot in table.iter() {
        if let Some(process) = slot {
            stats.total += 1;
            let proc = process.lock();
            // R98-1 FIX: Check orthogonal stopped flag before state.
            // Zombie/Terminated take priority, then stopped flag, then scheduler state.
            match proc.state {
                ProcessState::Zombie => stats.zombie += 1,
                ProcessState::Terminated => stats.terminated += 1,
                ProcessState::Stopped => stats.stopped += 1,
                _ if proc.stopped => stats.stopped += 1,
                ProcessState::Provisioning => stats.blocked += 1,
                ProcessState::Ready => stats.ready += 1,
                ProcessState::Running => stats.running += 1,
                ProcessState::Blocked => stats.blocked += 1,
                ProcessState::Sleeping => stats.sleeping += 1,
            }
        }
    }

    stats
}

/// Computes the total cgroup-charged memory bytes for a process.
///
/// R143-1 FIX: Used by cgroup migration to transfer memory charges from
/// source to destination cgroup. Sums:
/// 1. mmap_regions (excluding PROT_NONE reservations which never charged)
/// 2. brk heap (page-aligned brk - brk_start)
/// 3. elf_charged_bytes (PT_LOAD segments + user stack from ELF loader)
/// 4. mprotect_pending_bytes (R147-1 FIX: in-flight PROT_NONE→real charges)
///
/// This mirrors the uncharge logic in `free_process_resources()`.
pub fn compute_cgroup_charged_bytes(proc: &Process) -> u64 {
    // D3-ARC-MM-SHARED: Lock the shared MmState to read mmap/brk metadata.
    let mm = proc.mm.lock();

    // Sum mmap region charges, skipping PROT_NONE reservations (never charged).
    let mmap_bytes: u64 = mm
        .mmap_regions
        .iter()
        .filter_map(
            |(_base, len_with_flags): (&usize, &crate::syscall::MmapEntry)| {
                if len_with_flags.is_prot_none() || len_with_flags.is_shared() {
                    return None;
                }
                let len = crate::syscall::mmap_region_len(*len_with_flags) as u64;
                if len > 0 {
                    Some(len)
                } else {
                    None
                }
            },
        )
        .sum();
    // LEAD-MREMAP-MIGRATE-1 FIX: an in-flight mremap's reservation and claimed
    // source overstate what it charged; count only the charged bytes.
    let mmap_bytes = mmap_bytes.saturating_sub(mm.mremap_uncharged_reserve_bytes);

    // Compute brk heap charge (page-aligned).
    const PAGE_SIZE: usize = 0x1000;
    let brk_aligned = (mm.brk + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    let brk_start_aligned = (mm.brk_start + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    let heap_bytes = brk_aligned.saturating_sub(brk_start_aligned) as u64;

    // R144-1 FIX: Include pending brk growth that has been charged to the
    // cgroup but not yet reflected in mm.brk (lock dropped for PT ops).
    let pending_brk = mm.brk_pending_growth;

    // R147-1 FIX: Include pending mprotect PROT_NONE->real charges.
    let pending_mprotect = mm.mprotect_pending_bytes;

    // R149-3 FIX: Include pending exec (load_elf) charges.
    let pending_exec = mm.exec_pending_bytes;

    // M0-7 item7 SLICE 4: include an in-flight user-stack grow's DATA charge that
    // has been HARD-charged to the cgroup but not yet folded into elf_charged_bytes
    // (the Process lock is dropped for the grow's page-table work). Mirrors the
    // R144-1 brk_pending_growth term so a cgroup migration racing the lock-dropped
    // window transfers the in-flight stack charge instead of stranding it.
    let pending_stack = mm.stack_grow_pending_bytes;

    // ELF loader charges (PT_LOAD segments + user stack).
    let elf_bytes = mm.elf_charged_bytes;

    // J2-9 FIX: Include the page-table-frame kmem charge. MANDATORY for cgroup
    // migration correctness: cgroup migration transfers exactly
    // compute_cgroup_charged_bytes() from source to destination. If the pt term
    // were omitted, migration would under-transfer the pt bytes — the source
    // would later double-uncharge them (memory_current underflow → memory.max
    // bypass) and the destination would under-count. pt_charged_bytes is the
    // sole pt term (charged under the Process lock at sys_mmap Phase 3, so no
    // lock-dropped in-flight window exists that would need a transient mirror —
    // migration is Process-lock-atomic, see sys_cgroup_attach R155-5).
    let pt_bytes = mm.pt_charged_bytes;

    mmap_bytes
        .saturating_add(heap_bytes)
        .saturating_add(pending_brk)
        .saturating_add(pending_mprotect)
        .saturating_add(pending_exec)
        .saturating_add(pending_stack)
        .saturating_add(elf_bytes)
        .saturating_add(pt_bytes)
}

/// R171-CG1x0 FIX (M2-1 SLICE-0): reconcile the per-AS page-table provenance ledger
/// against the frames a `sys_munmap` prune reclaimed. Returns the bytes to uncharge
/// = `0x1000 * |reclaimed ∩ ledger|` and REMOVES the matched frames from the ledger.
///
/// This is the load-bearing anti-bypass primitive: a reclaimed table frame is debited
/// IFF this address space charged it (frame identity — on `sys_mmap` or mprotect
/// Path-A), so a frame that `prune_empty_tables_in_range` happened to reclaim but was
/// built UNCHARGED by brk/ELF (absent from the ledger) is correctly NOT debited — closing
/// the cross-origin `memory.max` under-count. Pure and side-effect-scoped to `ledger`
/// so the property is unit-testable without a live process context.
/// Trait for PT ledger operations (supports both FallibleOrderedMap and AdmittedMap)
pub trait PtLedger {
    fn remove(&mut self, key: &u64) -> Option<()>;
}

impl PtLedger for crate::fallible_map::FallibleOrderedMap<u64, ()> {
    fn remove(&mut self, key: &u64) -> Option<()> {
        self.remove(key)
    }
}

impl PtLedger for mm::AdmittedMap<u64, ()> {
    fn remove(&mut self, key: &u64) -> Option<()> {
        self.remove(key)
    }
}

pub fn pt_ledger_reconcile<I: Iterator<Item = u64>, M>(ledger: &mut M, reclaimed_phys: I) -> u64
where
    M: PtLedger,
{
    let mut pt_freed: u64 = 0;
    for fa in reclaimed_phys {
        if ledger.remove(&fa).is_some() {
            pt_freed = pt_freed.saturating_add(0x1000);
        }
    }
    pt_freed
}

/// In-kernel self-test for the R171-CG1x0 frame-identity PT ledger reconcile (the
/// anti-bypass core of M2-1 SLICE-0). Panics on failure; detected by `make test` /
/// `make boot-check` via the serial log. The full mmap/munmap integration (Phase-3
/// fold + free-after-remove ordering) is exercised by reaching userspace under
/// `boot-check`; this asserts the provenance arithmetic the syscall path relies on.
pub fn run_shared_fault_pt_ledger_self_test() {
    assert_eq!(MmState::shared_pt_bound(0x1000, 0x1000), Some(3));
    assert_eq!(MmState::shared_pt_bound(0x1ff000, 0x2000), Some(4));
    assert_eq!(
        MmState::shared_pt_bound((1 << 30) - 0x1000, 0x2000),
        Some(5)
    );
    assert_eq!(
        MmState::shared_pt_bound((1 << 39) - 0x1000, 0x2000),
        Some(6)
    );
    assert_eq!(MmState::shared_pt_bound(usize::MAX - 0xfff, 0x2000), None);
    assert_eq!(MmState::shared_pt_bound(0x1000, 0), None);

    let mut state = MmState::new(0x400000);
    let region = crate::fork::SharedAnonRegion::try_new(0x400000, 0x2000, 3).unwrap();
    state.shared_regions.try_insert(0x400000, region).unwrap();
    state.reserve_shared_fault_pt(None).unwrap();
    let capacity = state.shared_fault_pt_frames.capacity();
    let frames = [
        Some(PhysFrame::containing_address(PhysAddr::new(0x10000))),
        Some(PhysFrame::containing_address(PhysAddr::new(0x20000))),
        None,
    ];
    // Simulate refund failure: the extra reservation stays charged, but only
    // known frames can be reclaimed, never an unrelated uncharged frame.
    state.record_shared_fault_pt_charge(&frames, 3 * 0x1000);
    assert_eq!(state.pt_inherited_bytes, 0x1000);
    assert_eq!(state.pt_charged_bytes, 3 * 0x1000);
    let freed = state.reclaim_pt_charges([0x10000, 0x30000].into_iter());
    assert_eq!(freed, 0x1000);
    state.pt_charged_bytes -= freed;
    assert_eq!(state.shared_fault_pt_frames.capacity(), capacity);
    assert_eq!(state.reclaim_pt_charges([0x10000].into_iter()), 0);
    // Region removal alone cannot refund a table serving an adjacent VMA.
    state.shared_regions.clear();
    assert_eq!(state.shared_fault_pt_frames.len(), 1);
    let freed = state.reclaim_pt_charges([0x20000].into_iter());
    state.pt_charged_bytes -= freed;
    assert_eq!(freed, 0x1000);
    assert_eq!(state.pt_charged_bytes, state.pt_inherited_bytes);
    assert_eq!(state.shared_fault_pt_frames.capacity(), 0);
}

#[cfg(test)]
#[test]
fn shared_fault_pt_provenance_and_capacity() {
    run_shared_fault_pt_ledger_self_test();
}

/// R192-RES-2 + LEAD-ROLLBACK-PRUNE-LEDGER-1: a rolled-back mapping debits the
/// ledgered tables its rollback pruned, charges its unpruned tables to the
/// untracked basis and never inserts a ledger key.
#[cfg(test)]
#[test]
fn r192_res_2_failed_populate_settles_pruned_and_surviving_tables() {
    let frame = |addr: u64| PhysFrame::<Size4KiB>::containing_address(PhysAddr::new(addr));
    let invariant = |state: &MmState| {
        state.pt_charged_bytes
            == state.pt_inherited_bytes + state.pt_charged_frames.len() as u64 * 0x1000
    };

    // A sibling's mapping charged and ledgered table A; this mapping built B,
    // C and D. Its rollback pruned A (left empty by the sibling), B and C; D
    // survives because a sibling's leaf now sits in it.
    let mut state = MmState::new(0);
    state.record_pt_charge(&[frame(0xA000)]);
    assert!(invariant(&state));
    let mut pruned = [frame(0xA000), frame(0xB000), frame(0xC000)];
    let mut recorded = [frame(0xD000), frame(0xC000), frame(0xB000)];
    let survivors = crate::populate::count_unpruned(&mut recorded, &mut pruned);
    assert_eq!(survivors, 1);
    assert_eq!(
        state.settle_failed_populate(&pruned, survivors),
        (0x1000, 0x1000)
    );
    assert!(state.pt_charged_frames.is_empty(), "no key for a survivor");
    assert_eq!(state.pt_charged_bytes, 0x1000);
    assert_eq!(state.pt_inherited_bytes, 0x1000);
    assert!(invariant(&state));

    // A forked child's ledger is not authoritative: nothing is debited, the
    // inherited basis rides to teardown as on munmap.
    let mut child = MmState::new(0);
    child.pt_ledger_authoritative = false;
    child.pt_charged_bytes = 0x3000;
    child.pt_inherited_bytes = 0x3000;
    assert_eq!(child.settle_failed_populate(&pruned, 0), (0, 0));
    assert_eq!(child.pt_charged_bytes, 0x3000);
    assert!(invariant(&child));
}

pub fn run_pt_ledger_self_test() {
    use crate::fallible_map::FallibleOrderedMap;
    const PT: u64 = 0x1000;

    // Ledger holds three CHARGED mmap PT frames (A, B, C by physical address).
    let (a, b, c) = (0x10_0000u64, 0x20_0000u64, 0x30_0000u64);
    // Two UNCHARGED frames (built by brk/ELF — mprotect Path-A is charged as of
    // SLICE-4a): X, Y — never ledgered.
    let (x, y) = (0x40_0000u64, 0x50_0000u64);

    let mut ledger: FallibleOrderedMap<u64, ()> = FallibleOrderedMap::new();
    ledger.try_reserve(3).expect("reserve pt ledger");
    assert!(ledger.try_insert(a, ()).expect("ins a").is_none());
    assert!(ledger.try_insert(b, ()).expect("ins b").is_none());
    assert!(ledger.try_insert(c, ()).expect("ins c").is_none());
    assert_eq!(ledger.len(), 3, "ledger holds three charged frames");

    // A munmap reclaims {A, X, Y}: only A is in the ledger ⇒ debit exactly 0x1000.
    // X and Y are UNCHARGED — debiting them would be the cross-origin memory.max
    // bypass. This is the property's whole point.
    let freed = pt_ledger_reconcile(&mut ledger, [a, x, y].into_iter());
    assert_eq!(
        freed, PT,
        "reclaim {{A,X,Y}} debits ONLY the charged frame A"
    );
    assert_eq!(ledger.len(), 2, "A removed; B,C remain");
    assert!(ledger.get(&a).is_none(), "A gone from ledger");

    // Re-reclaiming A (e.g. a buggy double-free) debits nothing (already removed) —
    // saturating / idempotent in the safe direction.
    let again = pt_ledger_reconcile(&mut ledger, core::iter::once(a));
    assert_eq!(
        again, 0,
        "double-reclaim of A debits nothing (no under-count)"
    );

    // Reclaiming the rest {B, C} drains the ledger exactly: 2 * 0x1000.
    let rest = pt_ledger_reconcile(&mut ledger, [b, c].into_iter());
    assert_eq!(
        rest,
        2 * PT,
        "reclaim {{B,C}} debits both remaining charged frames"
    );
    assert_eq!(
        ledger.len(),
        0,
        "ledger empty after all charged frames reclaimed"
    );

    // A reclaim against an empty/non-authoritative ledger (e.g. a forked child's
    // inherited region) debits nothing — the basis rides to teardown (over-count-safe).
    let none = pt_ledger_reconcile(&mut ledger, [x, y, a, b].into_iter());
    assert_eq!(none, 0, "empty ledger debits nothing");
}

/// M2-1 SLICE-4a: in-kernel self-test for `MmState::record_pt_charge` — the
/// extracted, unit-tested PT-charge fold that `sys_mprotect` Path-A now uses to
/// charge the page-table frames a `PROT_NONE -> real` materialization builds
/// (mirror of the inline `sys_mmap` Phase-3 fold). Validates INVARIANT I' on the
/// ledgered-success branch, the data/PT split guard (charge == frame count, NOT
/// region bytes), and the telescoping round-trip through the REAL
/// `pt_ledger_reconcile` (the munmap reclaim path). Panics on failure; detected
/// by `make test` / `make boot-check` via the serial log. (The OOM-fallback
/// branch — `pt_inherited_bytes` — is not unit-forced here, same as the mmap
/// fold; it is over-count-safe by construction and exercised only under heap
/// exhaustion.)
pub fn run_record_pt_charge_self_test() {
    use x86_64::structures::paging::PhysFrame;
    const PT: u64 = 0x1000;

    let frame = |pa: u64| -> PhysFrame<Size4KiB> {
        PhysFrame::containing_address(x86_64::PhysAddr::new(pa))
    };
    // INVARIANT I': pt_charged_bytes == pt_inherited_bytes + |ledger| * 0x1000.
    let inv = |mm: &MmState| -> bool {
        mm.pt_charged_bytes == mm.pt_inherited_bytes + (mm.pt_charged_frames.len() as u64) * PT
    };

    // Fresh AS: authoritative, all zero (I' holds: 0 == 0 + 0).
    let mut mm = MmState::new(0);
    assert!(inv(&mm), "fresh AS satisfies I'");
    assert_eq!(mm.pt_charged_bytes, 0);
    assert!(mm.pt_ledger_authoritative);

    // RF178-12: synchronous #PF commits are allocation-free and put PT bytes in
    // the wholesale-teardown basis. Neither the ledger length nor its retained
    // capacity may change on the full-DATA or PT-only partial-publication path.
    let mut fault_mm = MmState::new(0);
    fault_mm.elf_charged_bytes = 9 * PT;
    fault_mm.stack_floor_committed = 0x7000_0000;
    fault_mm.stack_grow_in_progress = true;
    let ledger_len = fault_mm.pt_charged_frames.len();
    let ledger_capacity = fault_mm.pt_charged_frames.capacity();
    fault_mm.commit_fault_stack_grow(3 * PT, 2 * PT, 0x6fff_d000);
    assert_eq!(fault_mm.elf_charged_bytes, 12 * PT);
    assert_eq!(fault_mm.pt_charged_bytes, 2 * PT);
    assert_eq!(fault_mm.pt_inherited_bytes, 2 * PT);
    assert_eq!(fault_mm.stack_floor_committed, 0x6fff_d000);
    assert!(!fault_mm.stack_grow_in_progress);
    assert_eq!(fault_mm.pt_charged_frames.len(), ledger_len);
    assert_eq!(fault_mm.pt_charged_frames.capacity(), ledger_capacity);
    assert!(inv(&fault_mm), "synchronous full commit preserves I'");

    // A mapper can publish an intermediate PT and then fail before its first
    // leaf. Account the PT, keep the DATA floor unchanged, and clear the grow
    // reservation before the architectural caller terminates the task.
    fault_mm.stack_grow_in_progress = true;
    let unchanged_floor = fault_mm.stack_floor_committed;
    fault_mm.commit_fault_stack_grow(0, PT, unchanged_floor);
    assert_eq!(fault_mm.elf_charged_bytes, 12 * PT);
    assert_eq!(fault_mm.pt_charged_bytes, 3 * PT);
    assert_eq!(fault_mm.pt_inherited_bytes, 3 * PT);
    assert_eq!(fault_mm.stack_floor_committed, unchanged_floor);
    assert!(!fault_mm.stack_grow_in_progress);
    assert_eq!(fault_mm.pt_charged_frames.len(), ledger_len);
    assert_eq!(fault_mm.pt_charged_frames.capacity(), ledger_capacity);
    assert!(inv(&fault_mm), "PT-only fatal partial commit preserves I'");

    // 1) LEDGERED-SUCCESS branch: record 3 distinct PT frames (as mprotect Path-A
    //    does for a freshly-materialized region). pt_charged_bytes rises by
    //    EXACTLY 3 * PT — NOT the region's DATA bytes: this is the guard against
    //    the allocate_data_frame mis-wire that would route DATA pages through the
    //    recording trait and over-charge ~100%. The ledger grows by 3 (frame
    //    identity), the inherited basis is untouched, authoritative stays true.
    let (a, b, c) = (0x10_0000u64, 0x20_0000u64, 0x30_0000u64);
    mm.record_pt_charge(&[frame(a), frame(b), frame(c)]);
    assert_eq!(
        mm.pt_charged_bytes,
        3 * PT,
        "charged the PT-frame COUNT, not data bytes"
    );
    assert_eq!(
        mm.pt_charged_frames.len(),
        3,
        "three frames ledgered by identity"
    );
    assert_eq!(
        mm.pt_inherited_bytes, 0,
        "ledgered branch leaves the inherited basis at 0"
    );
    assert!(mm.pt_ledger_authoritative, "AS stays authoritative");
    assert!(inv(&mm), "I' holds after the ledgered charge");

    // 2) Empty record is a no-op (the pt_bytes == 0 fast path).
    mm.record_pt_charge(&[]);
    assert_eq!(mm.pt_charged_bytes, 3 * PT, "empty record is a no-op");
    assert!(inv(&mm));

    // 3) TELESCOPING round-trip: reclaim the exact frames via the REAL
    //    pt_ledger_reconcile (the munmap reclaim path mprotect Path-A regions ride).
    //    Each charged frame debits exactly PT; draining pt_charged_bytes leaves I'
    //    holding at 0 == 0 + 0 — charge == reclaim, the whole point of SLICE-4a.
    let freed = pt_ledger_reconcile(&mut mm.pt_charged_frames, [a, b, c].into_iter());
    assert_eq!(
        freed,
        3 * PT,
        "reconcile debits exactly the three charged frames"
    );
    mm.pt_charged_bytes = mm.pt_charged_bytes.saturating_sub(freed);
    assert_eq!(
        mm.pt_charged_bytes, 0,
        "pt_charged_bytes telescopes to 0 on matched reclaim"
    );
    assert_eq!(mm.pt_charged_frames.len(), 0, "ledger empty after reclaim");
    assert!(inv(&mm), "I' holds after the matched reclaim");

    // 4) Cross-origin guard: reclaiming frames NOT in the ledger debits 0 — an
    //    uncharged brk/ELF frame is never debited (the anti-bypass property the
    //    frame-identity ledger exists for, here for the mprotect lane).
    let (x, y) = (0x40_0000u64, 0x50_0000u64);
    let none = pt_ledger_reconcile(&mut mm.pt_charged_frames, [x, y].into_iter());
    assert_eq!(
        none, 0,
        "reclaim of unledgered frames debits nothing (no bypass)"
    );

    // 5) INHERITED-basis coexistence: an AS born with a fork-inherited basis that
    //    then records its OWN mprotect-materialized frames keeps I' across BOTH
    //    lanes (inherited wholesale + own frame-identity).
    let mut child = MmState::new(0);
    child.pt_inherited_bytes = 5 * PT; // simulate fork inheritance basis
    child.pt_charged_bytes = 5 * PT; // I' holds: 5PT == 5PT + 0
    child.pt_ledger_authoritative = false;
    assert!(inv(&child), "inherited-only child satisfies I'");
    child.record_pt_charge(&[frame(a), frame(b)]);
    assert_eq!(child.pt_charged_bytes, 7 * PT, "inherited 5PT + own 2PT");
    assert_eq!(
        child.pt_charged_frames.len(),
        2,
        "own frames ledgered by identity"
    );
    assert_eq!(
        child.pt_inherited_bytes,
        5 * PT,
        "inherited basis untouched by ledgered charge"
    );
    assert!(
        child.pt_ledger_authoritative,
        "child flips authoritative once it tracks own frames"
    );
    assert!(inv(&child), "I' holds across inherited + ledgered lanes");
}

/// M0-7 item7 SLICE 4: pure unit test for the stack-grow accounting STATE MACHINE —
/// the `stack_grow_floor` RLIMIT clamp and the FA-04 `commit_stack_grow` move. No
/// Process / page-table / cgroup context is needed (the cgroup-charge telescoping is
/// proven separately by `cgroup::run_stack_grow_cgroup_self_test`). Panics on failure;
/// detected by `make test` / `make boot-check` via the serial log.
pub fn run_stack_grow_accounting_self_test() {
    use crate::elf_loader::{
        stack_grow_floor, user_stack_mapped_floor, user_stack_usable_floor, USER_STACK_TOP,
    };
    const PAGE: usize = 0x1000;

    // ── grow_floor clamp (the RLIMIT_STACK → lowest growable VA mapping) ──
    let mapped_floor = user_stack_mapped_floor() as usize;
    let usable_floor = user_stack_usable_floor() as usize;
    let writable_extent = USER_STACK_TOP as usize - usable_floor; // == SIZE - GUARD

    // Default rlim_cur (== the writable extent) ⇒ floor == the architectural mapped floor:
    // on a default process the whole window-minus-guard is already eager-mapped, so there
    // is NO lazy region to grow into (a real grow would be ENOMEM — SLICE 5 splits this).
    assert_eq!(
        stack_grow_floor(writable_extent as u64),
        usable_floor,
        "default RLIMIT_STACK => grow_floor == architectural usable floor"
    );
    // An INFINITE rlim_cur clamps to the SAME floor — the load-bearing min(): a raised
    // soft limit can never push the growable region below the architectural window.
    assert_eq!(
        stack_grow_floor(u64::MAX),
        usable_floor,
        "infinite RLIMIT_STACK clamps to the usable floor (window bound)"
    );
    // A SMALLER limit (1 page) ⇒ a HIGHER floor (one page growable below TOP).
    assert_eq!(
        stack_grow_floor(PAGE as u64),
        USER_STACK_TOP as usize - PAGE,
        "1-page RLIMIT_STACK ⇒ floor one page below TOP"
    );
    // A partial-page limit rounds the extent DOWN (a SMALLER region, the conservative
    // direction) so the floor stays page-aligned.
    assert_eq!(
        stack_grow_floor((PAGE + 1) as u64),
        USER_STACK_TOP as usize - PAGE,
        "partial-page RLIMIT_STACK rounds the extent down (page-aligned floor)"
    );
    // Whatever the limit, the floor is page-aligned and within [usable_floor, TOP].
    for &r in &[
        0u64,
        1,
        PAGE as u64,
        writable_extent as u64,
        writable_extent as u64 + PAGE as u64,
        u64::MAX,
    ] {
        let f = stack_grow_floor(r);
        assert_eq!(f & (PAGE - 1), 0, "grow_floor must be page-aligned");
        assert!(
            f >= usable_floor && f <= USER_STACK_TOP as usize,
            "grow_floor within [usable_floor, TOP]"
        );
    }

    // ── commit_stack_grow: the FA-04 move (pending lane → elf_charged_bytes) ──
    let mut mm = MmState::new(0);
    let old_floor = mapped_floor;
    let new_floor = old_floor - 4 * PAGE;
    let grow = (4 * PAGE) as u64;
    // Simulate Phase-0/1 arming: reservation set, the grow DATA in the pending lane, and a
    // prior elf charge present (the initial eager stack already lives in elf_charged_bytes).
    mm.elf_charged_bytes = (9 * PAGE) as u64;
    mm.stack_floor_committed = old_floor;
    mm.stack_grow_in_progress = true;
    mm.stack_grow_pending_bytes = grow;
    let elf_before = mm.elf_charged_bytes;
    mm.commit_stack_grow(grow, new_floor);
    // FA-04: the grow DATA lands in elf_charged_bytes — the ONE bucket that
    // free_process_resources (process.rs:4992) AND compute_cgroup_charged_bytes
    // (process.rs:5433) BOTH read, and fork inherits — so a stack-growing exit cannot
    // strand a charge (the vm_charged_bytes home would have, → delete_cgroup DoS).
    assert_eq!(
        mm.elf_charged_bytes,
        elf_before + grow,
        "grow DATA folded into elf_charged_bytes (FA-04 home)"
    );
    assert_eq!(
        mm.stack_grow_pending_bytes, 0,
        "pending lane drained by the commit"
    );
    assert_eq!(
        mm.stack_floor_committed, new_floor,
        "watermark advanced to new_floor"
    );
    assert!(
        !mm.stack_grow_in_progress,
        "reservation cleared by the commit"
    );

    // compute_cgroup_charged_bytes summand wiring: an in-flight pending lane is counted
    // (so a cgroup migration racing the lock-dropped window transfers it). Re-arm and
    // assert the field is the one summed — proven at the FIELD level here; the live
    // compute() sum over a real Process is exercised by the cgroup migration self-test.
    mm.stack_grow_pending_bytes = grow;
    assert_eq!(
        mm.stack_grow_pending_bytes, grow,
        "pending lane holds the in-flight grow DATA between arm and commit"
    );
}

/// 进程统计信息
#[derive(Debug, Default, Clone, Copy)]
pub struct ProcessStats {
    pub total: usize,
    pub ready: usize,
    pub running: usize,
    pub stopped: usize,
    pub blocked: usize,
    pub sleeping: usize,
    pub zombie: usize,
    pub terminated: usize,
}

impl ProcessStats {
    pub fn print(&self) {
        klog!(Info, "=== Process Statistics ===");
        klog!(Info, "Total:      {}", self.total);
        klog!(Info, "Ready:      {}", self.ready);
        klog!(Info, "Running:    {}", self.running);
        klog!(Info, "Stopped:    {}", self.stopped);
        klog!(Info, "Blocked:    {}", self.blocked);
        klog!(Info, "Sleeping:   {}", self.sleeping);
        klog!(Info, "Zombie:     {}", self.zombie);
        klog!(Info, "Terminated: {}", self.terminated);
    }
}

// ========== OOM Killer 回调实现 ==========

/// Committed resident footprint used by the allocation-free OOM scan.
fn oom_resident_pages(state: &MmState) -> u64 {
    let rss_bytes = state
        .mmap_regions
        .iter()
        .fold(0usize, |total, (&base, &entry)| {
            // U05-1 FIX: PROT_NONE VMAs reserve address space but do
            // not own resident frames. Counting them as RSS lets a
            // process win OOM victim selection merely by reserving a
            // large sparse range. Keep the snapshot aligned with the
            // cgroup charge invariant and skip non-resident entries.
            if entry.is_prot_none() {
                total
            } else if entry.is_shared() {
                // Shared-anonymous regions are demand-paged; charge
                // only materialized resident pages to OOM selection.
                let resident = state
                    .shared_regions
                    .get(&base)
                    .map(|region| region.resident_pages())
                    .unwrap_or(0);
                total.saturating_add(resident.saturating_mul(4096))
            } else if entry.is_lazy_anon() {
                // Lazy private-anonymous regions track materialized resident
                // pages in `state.lazy_anon_resident_bytes` below.
                total
            } else {
                total.saturating_add(crate::syscall::mmap_region_len(entry))
            }
        });
    // Match the committed charge model without counting in-flight reservations.
    // brk_start may be unaligned; count the same page interval as sys_brk.
    let ceil_pages = |bytes: usize| (bytes / 4096) as u64 + u64::from(bytes % 4096 != 0);
    let heap_pages = ceil_pages(state.brk).saturating_sub(ceil_pages(state.brk_start));
    let eager_mremap_uncharged = state
        .mremap_uncharged_reserve_bytes
        .saturating_sub(state.mremap_lazy_uncharged_reserve_bytes);
    (rss_bytes as u64)
        .saturating_sub(eager_mremap_uncharged)
        .saturating_add(state.lazy_anon_resident_bytes)
        .saturating_add(heap_pages.saturating_mul(4096))
        .saturating_add(state.elf_charged_bytes)
        .saturating_add(state.pt_charged_bytes)
        / 4096
}

#[cfg(test)]
#[test]
fn audit_20261031_oom_counts_heap_image_and_page_tables() {
    let mut state = MmState::new(0);
    state.brk_start = 0x400001;
    state.brk = 0x404001;
    state.elf_charged_bytes = 8 * 4096;
    state.pt_charged_bytes = 3 * 4096;
    assert_eq!(oom_resident_pages(&state), 15);
    // Reservations have not necessarily materialized into physical pages.
    state.brk_pending_growth = 100 * 4096;
    state.exec_pending_bytes = 100 * 4096;
    state.stack_grow_pending_bytes = 100 * 4096;
    assert_eq!(oom_resident_pages(&state), 15);
}

#[cfg(test)]
#[test]
fn audit_20261031_oom_excludes_sparse_and_mremap_reservations() {
    let mut state = MmState::new(0);
    state
        .mmap_regions
        .try_insert(0x400000, crate::syscall::MmapEntry::prot_none(1 << 30))
        .unwrap();
    state
        .mmap_regions
        .try_insert(
            0x80000000,
            crate::syscall::MmapEntry::from_len_flags(3 * 4096, 0),
        )
        .unwrap();
    state.mremap_uncharged_reserve_bytes = 2 * 4096;
    state
        .mmap_regions
        .try_insert(
            0x90000000,
            crate::syscall::MmapEntry::from_len_flags(
                1024 * 4096,
                crate::syscall::MMAP_REGION_FLAG_LAZY_ANON
                    | crate::syscall::MMAP_REGION_FLAG_UNFAULTED,
            ),
        )
        .unwrap();
    // Untouched lazy private VMA must contribute 0 resident pages to OOM RSS.
    assert_eq!(oom_resident_pages(&state), 1);
    // In-flight lazy mremap relocation reservation (PENDING_MAP | LAZY_ANON)
    // must neither inflate RSS nor under-subtract unrelated eager VMAs.
    state
        .mmap_regions
        .try_insert(
            0xa0000000,
            crate::syscall::MmapEntry::from_len_flags(
                1025 * 4096,
                crate::syscall::MMAP_REGION_FLAG_PENDING_MAP
                    | crate::syscall::MMAP_REGION_FLAG_LAZY_ANON,
            ),
        )
        .unwrap();
    state.mremap_uncharged_reserve_bytes += 4096;
    state.mremap_lazy_uncharged_reserve_bytes += 4096;
    assert_eq!(oom_resident_pages(&state), 1);
    state.mmap_regions.remove(&0xa0000000);
    state.mremap_uncharged_reserve_bytes -= 4096;
    state.mremap_lazy_uncharged_reserve_bytes -= 4096;
    state.lazy_anon_resident_bytes = 2 * 4096;
    assert_eq!(oom_resident_pages(&state), 3);
    state.lazy_anon_resident_bytes = 0;
    state.brk_start = 0x1000;
    state.brk = 0x11000;
    let small = mm::OomProcessInfo {
        pid: 100,
        generation: 1,
        tgid: 100,
        uid: 1000,
        gid: 1000,
        rss_pages: 1,
        nice: 0,
        oom_score_adj: 0,
        has_mm: true,
        is_kernel_thread: false,
    };
    let large = mm::OomProcessInfo {
        rss_pages: oom_resident_pages(&state),
        ..small
    };
    assert_eq!(large.rss_pages, 17);
    assert!(mm::score_oom_process(&large) > mm::score_oom_process(&small));
}

#[cfg(test)]
mod process_arc_freelist_tests {
    use super::*;

    fn test_charge() -> HeapCharge {
        try_reserve_heap(HeapClass::CoreProcess, 512)
            .expect("reserve test CoreProcess charge")
            .commit()
            .expect("commit test CoreProcess charge")
    }

    #[test]
    fn freelist_fills_exhausts_and_recycles_o1() {
        let mut table = ProcessArcChargeTable::<4>::new();
        let s0 = table.install(1, test_charge()).unwrap();
        let s1 = table.install(2, test_charge()).unwrap();
        let s2 = table.install(3, test_charge()).unwrap();
        let s3 = table.install(4, test_charge()).unwrap();
        assert_eq!([s0, s1, s2, s3], [0, 1, 2, 3]);
        assert!(table.install(5, test_charge()).is_err());

        // Out-of-order release pushes onto LIFO freelist; next installs pop O(1).
        drop(table.try_take_charge(s1, 2).unwrap());
        drop(table.try_take_charge(s3, 4).unwrap());
        assert_eq!(table.free_len, 2);
        let r0 = table.install(6, test_charge()).unwrap();
        let r1 = table.install(7, test_charge()).unwrap();
        assert_eq!([r0, r1], [s3, s1]);
        assert_eq!(table.free_len, 0);
        assert!(table.install(8, test_charge()).is_err());

        drop(table.try_take_charge(s0, 1).unwrap());
        drop(table.try_take_charge(s2, 3).unwrap());
        drop(table.try_take_charge(r0, 6).unwrap());
        drop(table.try_take_charge(r1, 7).unwrap());
        assert_eq!(table.free_len, 4);
    }

    #[test]
    fn freelist_rejects_out_of_range_stale_generation_and_double_release() {
        let mut table = ProcessArcChargeTable::<2>::new();
        assert_eq!(
            table.try_take_charge(2, 1).unwrap_err(),
            ProcessArcReleaseError::OutOfRange
        );
        assert_eq!(
            table.try_take_charge(0, 1).unwrap_err(),
            ProcessArcReleaseError::DoubleRelease
        );

        let slot = table.install(10, test_charge()).unwrap();
        assert_eq!(
            table.try_take_charge(slot, 9).unwrap_err(),
            ProcessArcReleaseError::StaleGeneration
        );
        drop(table.try_take_charge(slot, 10).unwrap());
        assert_eq!(
            table.try_take_charge(slot, 10).unwrap_err(),
            ProcessArcReleaseError::DoubleRelease
        );

        // Recycled slot gets a strictly newer generation; old generation stays rejected.
        let recycled = table.install(11, test_charge()).unwrap();
        assert_eq!(recycled, slot);
        assert_eq!(
            table.try_take_charge(recycled, 10).unwrap_err(),
            ProcessArcReleaseError::StaleGeneration
        );
        drop(table.try_take_charge(recycled, 11).unwrap());
    }

    #[test]
    fn allocator_single_use_capability_preserved_across_recycle() {
        let alloc1 = ProcessArcAllocator::try_install(test_charge()).expect("install alloc1");
        let copy1 = alloc1;
        let layout = Layout::from_size_align(64, 8).unwrap();
        let ptr1 = alloc1.allocate(layout).expect("first allocation succeeds");
        assert!(
            copy1.allocate(layout).is_err(),
            "copied allocator must remain single-use"
        );
        unsafe { alloc1.deallocate(ptr1.cast(), layout) };

        // After deallocation, old capability cannot allocate again even if its slot is reused.
        let alloc2 = ProcessArcAllocator::try_install(test_charge()).expect("install alloc2");
        assert!(
            copy1.allocate(layout).is_err(),
            "stale generation must not allocate into a recycled slot"
        );
        alloc2.cancel_failed_allocation();
    }
}

/// Return the highest-scoring currently observable OOM victim without allocating.
/// Every lock in this recovery scan is nonblocking: a contended table, PCB, mm,
/// or credential object is deferred to a later allocator-failure poll.
pub fn oom_snapshot() -> Option<mm::OomProcessInfo> {
    let table = PROCESS_TABLE.try_lock()?;
    let mut best = None;
    let mut best_score = i64::MIN;

    for process in table.iter().flatten() {
        let proc = match process.try_lock() {
            Some(proc) => proc,
            None => continue,
        };
        if matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated) {
            continue;
        }

        let rss_pages = {
            let mm_state = match proc.mm.try_lock() {
                Some(mm_state) => mm_state,
                None => continue,
            };
            oom_resident_pages(&mm_state)
        };

        let (uid, gid) = {
            let creds = match proc.credentials.try_read() {
                Some(creds) => creds,
                None => continue,
            };
            (creds.uid, creds.gid)
        };

        let candidate = mm::OomProcessInfo {
            pid: proc.pid,
            generation: proc.generation,
            tgid: proc.tgid,
            uid,
            gid,
            rss_pages,
            nice: proc.nice,
            oom_score_adj: proc.oom_score_adj,
            has_mm: proc.memory_space != 0,
            is_kernel_thread: proc.memory_space == 0,
        };
        let score = mm::score_oom_process(&candidate);
        if score > best_score {
            best_score = score;
            best = Some(candidate);
        }
    }

    best
}

/// Post a generation-bound deferred exit request for the selected OOM victim.
/// Validation and publication share one PCB try-lock, so PID reuse cannot redirect
/// the kill and contention cannot deadlock an allocation recovery path.
pub fn oom_kill(pid: ProcessId, generation: u64, exit_code: i32) -> bool {
    let proc_arc = match try_get_process(pid) {
        Some(Some(proc_arc)) => proc_arc,
        Some(None) | None => return false,
    };
    let mut proc = match proc_arc.try_lock() {
        Some(proc) => proc,
        None => return false,
    };
    if proc.pid != pid || proc.generation != generation {
        return false;
    }

    let post = request_process_exit_locked(&mut proc, exit_code, crate::get_ticks());
    // GAP-5 slice 4 G2: the threads share the victim's memory, so killing one
    // frees nothing; its teardown ends the whole group.
    if post != FatalExitPost::None {
        proc.group_fatal = true;
    }
    drop(proc);
    finish_process_exit_request(post)
}

/// OOM killer 调用的时间戳函数
///
/// 返回当前时间戳（毫秒）
pub fn oom_timestamp() -> u64 {
    time::current_timestamp_ms()
}

/// 注册 OOM killer 回调
///
/// 在内核初始化时调用，将进程管理函数注册到 OOM killer
pub fn register_oom_callbacks() {
    mm::register_oom_callbacks(oom_snapshot, oom_kill, oom_timestamp);
    mm::register_oom_cache_reclaim_callback(crate::kstack_flush::reclaim_cached_kstack_pages);
    klog!(Info, "  OOM killer callbacks registered");
}

/// Whether a process exit/termination event must be logged unconditionally
/// via `klog_always!`.
///
/// PID 1 exit/termination lines are parsed as completion oracles by boot,
/// syscall, musl, mitigation, and SMP gates, and non-zero exits carry
/// fault/signal diagnostics. Routine `pid > 1 && exit_code == 0` thread and
/// child exits are downgraded to `klog!(Debug, ...)` so concurrent worker
/// exits do not serialize on the IRQ-masked serial spinlock or leak non-init
/// PIDs into release serial logs (R104-2).
#[inline]
pub const fn should_klog_process_exit_always(pid: ProcessId, exit_code: i32) -> bool {
    pid == 1 || exit_code != 0
}

#[cfg(test)]
mod exit_klog_policy_tests {
    use super::should_klog_process_exit_always;

    #[test]
    fn should_klog_process_exit_always_scopes_to_pid1_and_nonzero_exits() {
        // PID 1 completion oracles must always be logged for both clean and abnormal exits.
        assert!(should_klog_process_exit_always(1, 0));
        assert!(should_klog_process_exit_always(1, 1));
        assert!(should_klog_process_exit_always(1, -9));

        // Routine non-init clean exits (worker threads / children) stay Debug-only.
        assert!(!should_klog_process_exit_always(2, 0));
        assert!(!should_klog_process_exit_always(42, 0));
        assert!(!should_klog_process_exit_always(65535, 0));

        // Abnormal / signal exits of any PID remain unconditionally logged.
        assert!(should_klog_process_exit_always(2, 1));
        assert!(should_klog_process_exit_always(42, 139));
        assert!(should_klog_process_exit_always(42, -11));
    }
}

#[cfg(test)]
mod exclusive_address_space_retry_tests {
    use super::{
        lock_for_exclusive_address_space, lock_for_exclusive_address_space_with,
        ExclusiveAddressSpaceError, Process, ProcessNameSnapshot, CGROUP_MIGRATE_SHARE_RETRIES,
        PROCESS_TABLE,
    };
    use crate::owner_lock::OwnerCpuMutex;
    use alloc::string::String;
    use alloc::sync::Arc;

    fn test_process(memory_space: usize) -> OwnerCpuMutex<Process> {
        let mut p = Process::new(10, 1, String::from("cg-test"), 10);
        p.memory_space = memory_space;
        OwnerCpuMutex::new(p)
    }

    #[test]
    fn retries_transient_contention_with_lock_dropped_and_succeeds() {
        let proc_lock = test_process(0x2000_0000);
        let mut recount_calls = 0usize;
        let mut backoff_calls = 0usize;

        let guard = lock_for_exclusive_address_space_with(
            &proc_lock,
            0x2000_0000,
            |ms| {
                assert_eq!(ms, 0x2000_0000);
                // Process lock must be held during the recount call.
                assert!(proc_lock.try_lock().is_none());
                recount_calls += 1;
                if recount_calls < 4 {
                    None
                } else {
                    Some(1)
                }
            },
            |attempt| {
                // Process lock must be DROPPED before backoff/yield.
                assert!(
                    proc_lock.try_lock().is_some(),
                    "process lock leaked into backoff on attempt {}",
                    attempt
                );
                assert_eq!(attempt, backoff_calls);
                backoff_calls += 1;
            },
        )
        .expect("transient contention must succeed once cleared");

        assert_eq!(guard.memory_space, 0x2000_0000);
        assert_eq!(recount_calls, 4);
        assert_eq!(backoff_calls, 3);
    }

    #[test]
    fn rejects_shared_and_changed_memory_space_immediately() {
        let proc_lock = test_process(0x3000_0000);
        let mut backoff_calls = 0usize;

        let shared = lock_for_exclusive_address_space_with(
            &proc_lock,
            0x3000_0000,
            |_| Some(2),
            |_| backoff_calls += 1,
        );
        assert_eq!(shared.err(), Some(ExclusiveAddressSpaceError::Shared(2)));
        assert_eq!(backoff_calls, 0);

        let changed = lock_for_exclusive_address_space_with(
            &proc_lock,
            0x4000_0000,
            |_| panic!("recount must not run when memory_space changed"),
            |_| backoff_calls += 1,
        );
        assert_eq!(
            changed.err(),
            Some(ExclusiveAddressSpaceError::MemorySpaceChanged)
        );
        assert_eq!(backoff_calls, 0);

        // Invariant revalidation across retry: if memory_space changes while
        // the lock is dropped for backoff, the next iteration rejects cleanly.
        let mut mid_recounts = 0usize;
        let mut mid_backoffs = 0usize;
        let mid_changed = lock_for_exclusive_address_space_with(
            &proc_lock,
            0x3000_0000,
            |_| {
                mid_recounts += 1;
                None
            },
            |_| {
                mid_backoffs += 1;
                proc_lock.lock().memory_space = 0x9999_0000;
            },
        );
        assert_eq!(
            mid_changed.err(),
            Some(ExclusiveAddressSpaceError::MemorySpaceChanged)
        );
        assert_eq!(mid_recounts, 1);
        assert_eq!(mid_backoffs, 1);
    }

    #[test]
    fn fails_closed_after_retry_budget_on_persistent_contention() {
        let proc_lock = test_process(0x5000_0000);
        let mut recount_calls = 0usize;
        let mut backoff_calls = 0usize;

        let res = lock_for_exclusive_address_space_with(
            &proc_lock,
            0x5000_0000,
            |_| {
                recount_calls += 1;
                None
            },
            |_| backoff_calls += 1,
        );
        assert_eq!(res.err(), Some(ExclusiveAddressSpaceError::Contended));
        assert_eq!(recount_calls, CGROUP_MIGRATE_SHARE_RETRIES);
        assert_eq!(backoff_calls, CGROUP_MIGRATE_SHARE_RETRIES - 1);
    }

    #[test]
    fn sole_owner_mm_fast_path_succeeds_in_o1_even_when_process_table_is_locked() {
        let process =
            Process::try_new_pcb(9101, 1, ProcessNameSnapshot::from_parts("cg-sole", ""), 10)
                .expect("PCB allocation must succeed in hosted test");
        process.lock().memory_space = 0x6000_0000;

        // Hold PROCESS_TABLE across the call: any O(N) table fallback would
        // deadlock or fail try_lock, proving the O(1) `Arc::strong_count(&proc.mm) == 1`
        // fast path returns immediately without touching PROCESS_TABLE.
        let _table_guard = PROCESS_TABLE.lock();
        let guard = lock_for_exclusive_address_space(&process, 9101, 0x6000_0000)
            .expect("sole-owner mm must succeed via O(1) fast path");
        assert_eq!(guard.memory_space, 0x6000_0000);
        drop(guard);

        let changed = lock_for_exclusive_address_space(&process, 9101, 0x6000_1000);
        assert_eq!(
            changed.err(),
            Some(ExclusiveAddressSpaceError::MemorySpaceChanged)
        );
    }

    #[test]
    fn shared_mm_bypasses_o1_fast_path_and_falls_back_to_table_recount() {
        let process = Process::try_new_pcb(
            9102,
            1,
            ProcessNameSnapshot::from_parts("cg-shared", ""),
            10,
        )
        .expect("PCB allocation must succeed in hosted test");
        let extra_mm_ref = {
            let mut proc = process.lock();
            proc.memory_space = 0x7000_0000;
            Arc::clone(&proc.mm)
        };
        assert_eq!(Arc::strong_count(&extra_mm_ref), 2);

        // Hold PROCESS_TABLE while `Arc::strong_count(&proc.mm) > 1`:
        // the O(1) fast path MUST NOT fire, so the fallback recount observes
        // table contention and fails closed with `Contended`.
        let _table_guard = PROCESS_TABLE.lock();
        let res = lock_for_exclusive_address_space(&process, 9102, 0x7000_0000);
        assert_eq!(res.err(), Some(ExclusiveAddressSpaceError::Contended));
        drop(_table_guard);
        drop(extra_mm_ref);
    }
}

#[cfg(test)]
mod process_hotpath_tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn terminal_switch_retry_policy_spins_before_halt() {
        for attempt in 0..TERMINAL_SWITCH_SPIN_RETRIES {
            assert_eq!(
                terminal_switch_retry_action(attempt),
                TerminalSwitchRetryAction::SpinBriefly
            );
        }
        assert_eq!(
            terminal_switch_retry_action(TERMINAL_SWITCH_SPIN_RETRIES),
            TerminalSwitchRetryAction::HaltUntilInterrupt
        );
    }

    #[test]
    fn defer_parent_reap_wake_only_for_self_exit_single_member() {
        assert!(should_defer_parent_reap_wake(true, true));
        assert!(!should_defer_parent_reap_wake(false, true));
        assert!(!should_defer_parent_reap_wake(true, false));
        assert!(!should_defer_parent_reap_wake(false, false));
    }

    #[test]
    fn address_space_free_batch_flushes_on_capacity_and_finish() {
        let mut batch = AddressSpaceFreeBatch::new();
        let mut flushed_chunks: Vec<usize> = Vec::new();
        let mut flushed_frames: Vec<u64> = Vec::new();

        let total = AS_FREE_BATCH_CAPACITY + 7;
        for i in 0..total {
            let frame = PhysFrame::containing_address(PhysAddr::new(0x10_0000 + (i as u64) * 4096));
            batch.push_with(frame, |chunk| {
                flushed_chunks.push(chunk.len());
                flushed_frames.extend(chunk.iter().map(|f| f.start_address().as_u64()));
            });
        }
        assert_eq!(flushed_chunks, alloc::vec![AS_FREE_BATCH_CAPACITY]);

        batch.finish_with(|chunk| {
            flushed_chunks.push(chunk.len());
            flushed_frames.extend(chunk.iter().map(|f| f.start_address().as_u64()));
        });
        assert_eq!(flushed_chunks, alloc::vec![AS_FREE_BATCH_CAPACITY, 7]);
        assert_eq!(flushed_frames.len(), total);
        for (i, &addr) in flushed_frames.iter().enumerate() {
            assert_eq!(addr, 0x10_0000 + (i as u64) * 4096);
        }
    }

    #[test]
    fn n2_1_fd_ceiling_1024_rlimit_and_reservation_bitmap() {
        assert_eq!(MAX_FD, 1024);
        assert_eq!(FD_RESERVATION_WORDS, 16);

        let limits = default_rlimits();
        assert_eq!(limits[RLIMIT_NOFILE].rlim_cur, 1024);
        assert_eq!(limits[RLIMIT_NOFILE].rlim_max, 1024);

        let mut fds = FdState::new();
        assert!(!fds.fd_is_reserved(512));
        assert!(!fds.fd_is_reserved(1023));
        assert!(!fds.set_fd_reserved(512, true));
        assert!(fds.fd_is_reserved(512));
        assert!(!fds.set_fd_reserved(1023, true));
        assert!(fds.fd_is_reserved(1023));
        // Out-of-range fds fail closed without panicking.
        assert!(!fds.set_fd_reserved(1024, true));
        assert!(!fds.fd_is_reserved(1024));
        assert!(!fds.set_fd_reserved(-1, true));
        assert!(!fds.fd_is_reserved(-1));
        assert!(fds.set_fd_reserved(512, false));
        assert!(!fds.fd_is_reserved(512));
        assert!(fds.set_fd_reserved(1023, false));
        assert!(!fds.fd_is_reserved(1023));
    }

    #[test]
    fn n4_vfork_detach_and_exec_swap_single_owner_contract() {
        mm::publish_heap_budgets();
        let parent = Process::try_new_pcb(
            1,
            0,
            ProcessNameSnapshot::from_parts("vfork-parent", ""),
            10,
        )
        .expect("parent PCB");
        let child =
            Process::try_new_pcb(2, 1, ProcessNameSnapshot::from_parts("vfork-child", ""), 10)
                .expect("child PCB");

        const SHARED_AS: usize = 0x5555_0000;
        const SHARED_USER_AS: usize = 0x5556_0000;
        const NEW_AS: usize = 0x6666_0000;
        const NEW_USER_AS: usize = 0x6667_0000;

        let shared_mm = {
            let mut p = parent.lock();
            p.memory_space = SHARED_AS;
            p.user_memory_space = SHARED_USER_AS;
            p.state = ProcessState::Blocked;
            Arc::clone(&p.mm)
        };
        {
            let mut c = child.lock();
            c.memory_space = SHARED_AS;
            c.user_memory_space = SHARED_USER_AS;
            c.mm = Arc::clone(&shared_mm);
            c.state = ProcessState::Zombie;
            c.exit_code = Some(42);
        }

        // Install into two unused PROCESS_TABLE slots (cleaned up by guard).
        let (parent_slot, child_slot) = {
            let mut table = PROCESS_TABLE.lock();
            let p_idx = table.len();
            table.try_push(Some(Arc::clone(&parent))).unwrap();
            let c_idx = table.len();
            table.try_push(Some(Arc::clone(&child))).unwrap();
            parent.lock().pid = p_idx;
            child.lock().pid = c_idx;
            (p_idx, c_idx)
        };
        struct SlotCleanup(usize, usize);
        impl Drop for SlotCleanup {
            fn drop(&mut self) {
                let mut table = PROCESS_TABLE.lock();
                if let Some(s) = table.get_mut(self.0) {
                    *s = None;
                }
                if let Some(s) = table.get_mut(self.1) {
                    *s = None;
                }
            }
        }
        let _cleanup = SlotCleanup(parent_slot, child_slot);

        // (0) If replacement `MmState` allocation fails (`None`), detach MUST
        // leave `memory_space` and `mm` coupled so parent-first reaping still
        // observes `share_count == 2` (`keep_address_space == true`) and the
        // child's subsequent reap owns both page-table and cgroup teardown.
        assert!(!detach_vfork_child_shared_vm_with_replacement(
            child_slot, &child, None
        ));
        assert_eq!(address_space_share_count(SHARED_AS), 2);
        assert_eq!(Arc::strong_count(&shared_mm), 3);
        assert_eq!(child.lock().memory_space, SHARED_AS);

        // (1) Exiting vfork child detaches shared memory_space + mm before
        // waking parent, while staying waitable with exit_code == Some(42).
        assert!(detach_vfork_child_shared_vm(child_slot, &child));
        assert_eq!(address_space_share_count(SHARED_AS), 1);
        assert_eq!(Arc::strong_count(&shared_mm), 2); // parent + local only
        {
            let c = child.lock();
            assert_eq!(c.memory_space, 0);
            assert_eq!(c.user_memory_space, 0);
            assert_eq!(c.state, ProcessState::Zombie);
            assert_eq!(c.exit_code, Some(42));
        }

        // (2) Re-attach child to shared AS and test `commit_exec_memory_space_swap`:
        // while parent is live, child does NOT own old_space and drops its mm ref.
        {
            let mut c = child.lock();
            c.memory_space = SHARED_AS;
            c.user_memory_space = SHARED_USER_AS;
            c.mm = Arc::clone(&shared_mm);
            c.state = ProcessState::Running;
        }
        let mm_bytes = mm::arc_charge_bytes::<OwnerCpuMutex<MmState>>().unwrap();
        let res1 = mm::try_reserve_heap(HeapClass::CoreProcess, mm_bytes).unwrap();
        let new_mm1 = Arc::try_new(OwnerCpuMutex::new(MmState::new(DEFAULT_MMAP_BASE))).unwrap();
        let exec_ns = crate::user_namespace::UserNamespace::new_child(
            crate::user_namespace::root_user_namespace(),
        )
        .unwrap();
        child.lock().user_ns = exec_ns.clone();
        new_mm1.lock().apply_exec_access(true, &exec_ns);
        assert!(
            shared_mm.lock().dumpable,
            "preparation preserves parent policy"
        );
        let (old_s, old_u, owns_old, owned_mm) = commit_exec_memory_space_swap(
            child_slot,
            &child,
            NEW_AS,
            NEW_USER_AS,
            Some((new_mm1, res1)),
        );
        assert_eq!((old_s, old_u), (SHARED_AS, SHARED_USER_AS));
        assert!(!owns_old, "surviving parent still owns SHARED_AS");
        assert!(owned_mm.is_none());
        assert_eq!(Arc::strong_count(&shared_mm), 2); // parent + local only
        {
            let c = child.lock();
            let mm = c.mm.lock();
            assert!(
                !mm.dumpable,
                "secure vfork exec must publish a nondumpable image"
            );
            assert!(Arc::ptr_eq(&mm.user_ns, &exec_ns));
        }
        assert!(shared_mm.lock().dumpable, "commit preserves parent policy");
        assert!(Arc::ptr_eq(
            &shared_mm.lock().user_ns,
            &crate::user_namespace::root_user_namespace(),
        ));

        // (3) If parent is already Terminated, child's exec swap takes sole final
        // ownership (`owns_old == true` and returns `owned_mm`).
        parent.lock().state = ProcessState::Terminated;
        {
            let mut c = child.lock();
            c.memory_space = SHARED_AS;
            c.user_memory_space = SHARED_USER_AS;
            c.mm = Arc::clone(&shared_mm);
        }
        let res2 = mm::try_reserve_heap(HeapClass::CoreProcess, mm_bytes).unwrap();
        let new_mm2 = Arc::try_new(OwnerCpuMutex::new(MmState::new(DEFAULT_MMAP_BASE))).unwrap();
        shared_mm.lock().dumpable = false;
        new_mm2.lock().apply_exec_access(false, &exec_ns);
        assert!(!shared_mm.lock().dumpable);
        let (old_s2, old_u2, owns_old2, owned_mm2) = commit_exec_memory_space_swap(
            child_slot,
            &child,
            NEW_AS,
            NEW_USER_AS,
            Some((new_mm2, res2)),
        );
        assert_eq!((old_s2, old_u2), (SHARED_AS, SHARED_USER_AS));
        assert!(
            owns_old2,
            "child is sole remaining owner once parent is Terminated"
        );
        assert!(owned_mm2.is_some());
        assert!(
            child.lock().mm.lock().dumpable,
            "ordinary exec resets dumpability"
        );
        assert!(
            !shared_mm.lock().dumpable,
            "old image policy remains unchanged"
        );
        assert!(Arc::ptr_eq(&child.lock().mm.lock().user_ns, &exec_ns));
        drop(owned_mm2);
    }
}
