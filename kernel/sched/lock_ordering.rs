//! Lock Ordering and Synchronization Documentation
//!
//! This module documents the global lock ordering for Zero-OS to prevent deadlocks
//! in SMP environments. All locks must be acquired in the order specified below.
//!
//! # E.4 Lockdep Implementation
//!
//! This module provides runtime deadlock detection (lockdep) with:
//! - Per-CPU lock stack tracking via `CpuLocal<LockStack>`
//! - Lock class identification via `LockClassKey`
//! - `LockdepMutex<T>` wrapper around `spin::Mutex` with ordering validation
//! - Optional dependency graph cycle detection (`lockdep_graph` feature)
//!
//! # Lock Ordering (Acquire in this order, release in reverse)
//!
//! ```text
//! Level 1 (Highest - Interrupt Control)
//! ├── IRQ disable
//! │
//! Level 2 (Per-CPU Data)
//! ├── Per-CPU locks (via CpuLocal)
//! │
//! Level 3 (Scheduler)
//! ├── READY_QUEUE
//! ├── CURRENT_PROCESS
//! ├── SCHEDULER_STATS
//! │
//! Level 4 (Memory Management)
//! ├── AS_PT_LOCKS[128] (page_table.rs) - per-address-space page-table lock shards (at most 1 held; never AS -> AS)
//! ├── KERNEL_PT_LOCK (page_table.rs) - shared kernel high-half & boot-root page tables (strictly AS_PT_LOCKS -> KERNEL_PT_LOCK; never reverse)
//! ├── PAGE_TABLE_MANAGER
//! ├── BUDDY_ALLOCATOR / FRAME_ALLOCATOR
//! ├── HEAP_ALLOCATOR (global_alloc)
//! │
//! Level 5 (Process/Thread)
//! ├── PROCESS_TABLE
//! ├── Process::inner (per-process mutex)
//! ├── MmState (Arc<Mutex<MmState>>) - D3-ARC-MM-SHARED: Process → MmState (never reverse)
//! │
//! Level 6 (VFS)
//! ├── VFS root lock
//! ├── Inode locks (per-inode)
//! ├── File table locks (per-process)
//! │
//! Level 7 (IPC)
//! ├── ENDPOINT_REGISTRY
//! ├── Pipe locks (per-pipe)
//! ├── Futex locks (per-futex)
//! │
//! Level 8 (Device/Driver)
//! ├── VGA_BUFFER / FRAMEBUFFER
//! ├── SERIAL_OWNER_CPU (terminal leaf: takes nothing, may be taken under any lock)
//! ├── Keyboard buffer
//! │
//! Level 9 (Audit/Security)
//! ├── AUDIT_RING
//! └── RNG_STATE
//! ```
//!
//! # Lock Ordering Rules
//!
//! 1. **Never acquire a higher-level lock while holding a lower-level lock**
//!    - If you hold PROCESS_TABLE (Level 5), you cannot acquire READY_QUEUE (Level 3)
//!
//! 2. **Interrupt handling restrictions**
//!    - IRQ handlers can only acquire Level 8+ locks
//!    - Never acquire scheduler or memory locks in IRQ context
//!
//! 3. **Per-process locks are independent**
//!    - Two different Process::inner locks can be held simultaneously
//!    - But avoid if possible (fork/clone edge cases)
//!
//! 4. **Spinlock vs Mutex**
//!    - Use spin::Mutex for short critical sections
//!    - Spin locks must not be held across yield/sleep
//!
//! # Current Lock Inventory
//!
//! | Lock | Module | Level | Type | Notes |
//! |------|--------|-------|------|-------|
//! | READY_QUEUE | sched/enhanced_scheduler.rs | 3 | Mutex<BTreeMap> | Per-CPU in SMP |
//! | CURRENT_PROCESS | sched/enhanced_scheduler.rs | 3 | Mutex<Option<Pid>> | Per-CPU in SMP |
//! | AS_PT_LOCKS[128] | mm/page_table.rs | 4 | [PtLockSlot; 128] | Per-address-space user page-table & CoW locks (keyed by canonical kernel CR3 PFN) |
//! | KERNEL_PT_LOCK | mm/page_table.rs | 4 | PtLockSlot | Shared kernel high-half & boot-root page-table lock (`AS_PT_LOCKS -> KERNEL_PT_LOCK` order) |
//! | PAGE_TABLE_MANAGER | mm/page_table.rs | 4 | Once<Mutex> | Global |
//! | BUDDY_ALLOCATOR | mm/buddy_allocator.rs | 4 | Mutex | Global |
//! | ALLOCATOR | mm/memory.rs | 4 | LockedHeap | Global |
//! | PROCESS_TABLE | kernel_core/process.rs | 5 | Array<Option<Arc<Mutex>>> | Global |
//! | CGROUP_REGISTRY | kernel_core/cgroup.rs | 5 | spin::RwLock<BTreeMap> | Global; NON-reentrant, take-and-drop only; IRQ/scheduler-context readers MUST use `try_lookup_cgroup` (R169-2/R170-1: blocking read vs IRQs-enabled writer = same-CPU self-deadlock) |
//! | CgroupNode.limits | kernel_core/cgroup.rs | 5 | Mutex<CgroupLimits> | Per-node leaf; snapshot-then-drop, never 2 held; IRQ/scheduler-context readers MUST use `try_lock` (R170-1: `set_limits` holds it IRQs-enabled — `get_effective_cpu_weight`/`charge_cpu_quota`/`cpu_quota_is_throttled` are the converted readers) |
//! | CPUSET_REGISTRY | sched/cpuset.rs | 5 | LockdepRwLock<Option<CpusetRegistry>> | Global cpuset topology; scheduler paths use only the non-blocking `try_read` form while a ready-queue lock is held |
//! | ROOT_CPUSET | sched/cpuset.rs | 5 | LockdepMutex<Option<Arc<CpusetNode>>> | Global root pointer; publish once during cpuset init and clone before releasing |
//! | VFS_ROOT | vfs/lib.rs | 6 | Arc<dyn Fs> | Global |
//!
//! ## J2-SHARED-CORE: cgroup charge/uncharge lock invariant
//!
//! The cgroup charge primitives (`try_charge_memory`/`uncharge_memory`,
//! `try_charge_fds`/`uncharge_fds`/`migrate_fd_charges`, and the future
//! ports/kmem/vfs_dir analogs) acquire CGROUP_REGISTRY (Level 5, via
//! `lookup_cgroup`) and CgroupNode.limits (Level 5). They are called with the
//! Process lock (Level 5) held — the established order Process → cgroup
//! (e.g. `allocate_fd`/`remove_fd`, and fork.rs charging memory under the parent
//! lock). They MUST NOT be called while holding PT_LOCK (4) or any net-binding
//! lock (Level 8): resolve the cgroup and charge BEFORE
//! entering, and uncharge AFTER leaving, that critical section. CGROUP_REGISTRY
//! is a non-reentrant `spin::RwLock`, so a charge primitive must never be invoked
//! while the registry read lock is already held on the same CPU (migration helpers
//! keep the target `Arc`s alive instead of holding the registry across calls).
//!
//! exception-path rule: synchronous user-stack #PF growth holds
//! `Process -> MmState` while probing cgroup, PT, and buddy state, but every
//! lower-level acquisition is try-only. The fixed cgroup ancestry and limit
//! snapshots are captured and all Level-5 guards are dropped before PT_LOCK;
//! PT-frame extensions then use atomics only. PT_LOCK and BUDDY_ALLOCATOR are
//! also acquired with `try_lock`, so this out-of-order exception path can fail
//! closed but can never wait and complete a lock cycle. USER_MODE proves it did
//! not interrupt a kernel thread already holding one of these locks.
//!
//! ProcessRegistryTransaction rule: `process::with_process_registry_txn`
//! is the ONLY sanctioned way to observe PROCESS_TABLE (Level 5) while a
//! `Process::inner` (Level 5) is already held (generalizing the R181-3 exception).
//! ALL acquisition inside it is try-only and fail-closed — Contention aborts and
//! callers surface EAGAIN/EBUSY — so no blocking cycle can form. Deadlock-freedom
//! derives SOLELY from try-only acquisition; the strictly-ascending-pid /
//! same-pid-dedupe rule enforced by `register()` applies ONLY to caller-held
//! `TxnProcessGuard`s and is a determinism/hygiene contract, NOT the safety basis
//! (`try_visit_all_except`'s transient per-slot guards are exempt and may try-lock
//! pids below a held guard). NO blocking variant of the scan may EVER be added on
//! the strength of the ordering discipline. FORBIDDEN inside the closure (same-CPU
//! silent infinite spin that lockdep CANNOT catch — PROCESS_TABLE / Process::inner
//! are plain `spin::Mutex`, not `LockdepMutex`): anything acquiring PROCESS_TABLE
//! or blocking-locking a `Process::inner` — `get_process` / `try_get_process` /
//! `current_generation` / `thread_group_size` / `address_space_share_count` /
//! `non_thread_group_vm_share_count` / `process_table_snapshot` — plus any
//! allocation (RF180-44: no Vec / `format!` / `klog!`), sleep, user copy, driver
//! IO, or blocking lock. Not for IRQ context (IRQ readers use the `try_get_process`
//! tri-state, R171-G5-1). The mutating blocking batch `request_exit_group_atomic`
//! (blocking closure of the clone-escape window is load-bearing) and the
//! skip-per-slot `oom_snapshot` (skip-not-abort recovery is load-bearing) stay
//! OUTSIDE this API; the `reparent_orphans` one-PCB-lock-at-a-time invariant
//! (process.rs) is unchanged and stricter for that path.
//! | ENDPOINT_REGISTRY | ipc/ipc.rs | 7 | Mutex<HashMap> | Global |
//! | VGA_BUFFER | drivers/vga_buffer.rs | 8 | Mutex | Global |
//! | SERIAL_OWNER_CPU | drivers/vga_buffer.rs | 8 (terminal leaf) | owner-CPU word, IRQs masked while held | Global |
//! | AUDIT_RING | audit/lib.rs | 9 | Mutex | Global |
//! | RNG_STATE | security/rng.rs | 9 | Mutex | Global |
//!
//! # Phase J.2: Per-Tenant (Per-Network-Namespace) TCP Budget Leaves
//!
//! The network stack's per-namespace TCP resource budgets and the per-cgroup
//! ephemeral-port budget (net/src/socket.rs) add the following Level-8 (Device)
//! **leaf** mutexes, charged/uncharged strictly nested under an already-held
//! parent lock and themselves acquiring NO further lock WHILE HELD (R169-I1: the
//! port_uncharge_pending row was previously missing from this ledger):
//!
//! ```text
//! sockets (SocketTable)           > tcp_sockets           > tcp_conns_shard[i]
//! sockets (SocketTable)           > tcp_sockets           > v6_tcp_conns_shard[i]
//! tcp_conns_shard[i] (64 shards)  > per_ns_conn_counts    > tcp_local_port_counts (J2-1 / ephemeral port index)
//! v6_tcp_conns_shard[i] (64)      > per_ns_conn_counts    (J2-1 IPv6 connection budget)
//! tcp_bindings (SocketTable)      > tcp_local_port_counts (O(1) ephemeral port selection leaf)
//! listen.lock (TcpListenState)    > per_ns_syn_counts      (J2-2 SYN-backlog budget)
//! sock.tcp (SocketState)          > per_ns_send_bytes      (J2-6 TX-memory budget)
//! sock.tcp (SocketState)          > per_ns_recv_bytes      (J2-4 RX-memory budget)
//! binding-lock (tcp/udp_bindings) > port_uncharge_pending  (J2-8 deferred port uncharge — GATES a later L5 acquire)
//! frag queues (FragmentCache)     > per_src_counts > per_ns_counts (R169-10 per-ns fragment triple-budget; per_ns_counts is the innermost leaf)
//! ```
//!
//! Rules (enforced by construction in socket.rs):
//! - `tcp_conns` and `v6_tcp_conns` are 64-shard hash tables (`ShardedConnMap`);
//!   at most ONE shard lock is ever held at a time (never two shards nested).
//!   `per_ns_conn_counts` and `tcp_local_port_counts` are pure leaves nested
//!   strictly under a shard lock (or `tcp_bindings` for `tcp_local_port_counts`)
//!   in fixed order `per_ns_conn_counts > tcp_local_port_counts`, so counts match
//!   live connection membership and never leak across single-key or lazy cap-hit
//!   stale-Weak pruning. Never acquire any shard lock (or call
//!   `cleanup_tcp_connection`) while holding `per_ns_conn_counts` or
//!   `tcp_local_port_counts`.
//! - `tcp_sockets` stores `Weak<SocketState>` for TCP sockets only; `run_tcp_timers`
//!   and `run_tcp_timers_blocking` snapshot bounded batches of 32 handles under
//!   `tcp_sockets.read()` and release it before touching any per-socket lock,
//!   never acquiring `sockets.read()` during the sweep.
//! - `per_ns_syn_counts` is ONLY taken while `listen.lock` is held (queue_syn /
//!   take_syn) OR in the listener-close drain's deferred `dec_ns_syn_by`, placed
//!   in the same proven safe context as `dec_ns_count`. Pure leaf.
//! - The root namespace (`NamespaceId(0)`, the host) is exempt from all three
//!   budgets; only non-root tenants are charged.
//! - `per_ns_send_bytes` is taken ONLY while `sock.tcp` is held (the
//!   tcp_send reserve + the 7 ESTABLISHED/FIN-state ACK reconciles + the
//!   apply_ack_and_cc caller reconcile + the cleanup_tcp_connection pre-null
//!   uncharge), OR in `impl Drop for SocketState` via `self.tcp.get_mut()` with
//!   NO other socket lock held (the close-non-keep catch-all). It acquires NO
//!   further lock. It transitively sits under `sockets` when a reconcile-bearing
//!   path runs while `sockets` is held (Drop of a last strong Arc removed under
//!   `sockets.write()`), so it must NEVER be acquired before `sock.tcp` or any
//!   `sockets`/`tcp_conns`/`listen.lock`. The per-TCB `ns_charged_send_bytes`
//!   mirror lets teardown uncharge the exact outstanding amount even though the
//!   byte total is a VARIABLE quantity, so no per-ns bytes leak when a TCB is
//!   freed without passing through `handle_ack`.
//! - `per_ns_recv_bytes` follows the SAME leaf discipline, taken only under
//!   `sock.tcp` (the RX gate/reconcile sites + the tcp_recv drain) or lock-free in
//!   `impl Drop`. It is a SOFT cap: the decide-only `try_charge_ns_recv_gate`
//!   releases the leaf before the buffer mutation + `reconcile_ns_recv`, so the
//!   per-ns aggregate may transiently overshoot by a bounded, self-correcting
//!   amount; it never under-counts (no isolation bypass). The send and recv leaves
//!   are independent siblings under `sock.tcp` — a path may take both, but only
//!   ever `sock.tcp > {send|recv}` leaf, never leaf > leaf, so no new cycle.
//! - `port_uncharge_pending` is a Level-8 leaf taken at the fold-by-cgid
//!   `enqueue_port_uncharge` choke-points (most under a binding lock
//!   `tcp_bindings`/`udp_bindings`, though some producers enqueue just AFTER
//!   dropping it) AND standalone in `drain_deferred_port_uncharges`. It acquires
//!   NO further lock WHILE HELD. Unlike the four byte/count leaves above it does NOT complete
//!   its accounting inline: it ENQUEUES a deferred per-cgroup port uncharge whose
//!   actual **Level-5 `CGROUP_REGISTRY`** acquire runs LATER, in process context
//!   (`drain_deferred_port_uncharges`, on the syscall-return / idle path with IRQs
//!   ENABLED — see scheduler_hook.rs). So this leaf is binding-lock-nested and
//!   lock-free *while held*, but it is the GATE for a DEFERRED L5 acquire that must
//!   NEVER run under a binding lock or in IRQ context — the deferred-queue design
//!   exists precisely to move that L5 work into a safe process-context point
//!   forced-drain-at-delete, R169-5 IRQs-enabled AP drain). Categorizing it
//!   as a plain "takes no further lock" leaf (without this deferred-L5 caveat)
//!   would understate the contract.
//!
//! # D1-ISO: TX Device-Ownership Gate (netns dataplane isolation)
//!
//! The type-enforced TX gate (net/src/stack.rs `tx_auth` + kernel_core
//! net_namespace.rs `net_ns_owns_device`) adds these Level-8 reads on the
//! physical TX paths:
//!
//! ```text
//! NET_NS_BY_ID (RwLock read)         > NetNamespace.devices (RwLock read)
//! NET_REGISTRY.devices (RwLock read)   [always released before any per-device Mutex]
//! ```
//!
//! - The pair `NET_NS_BY_ID > devices` is taken ONLY inside
//!   `net_ns_owns_device` at token MINT time (leaf pair — never held together
//!   with the device-registry lock, any socket lock, or the per-device Mutex).
//!   Both physical sinks mint BEFORE taking `sock.operation`; the device
//!   callback that later runs under `sock.operation` holds ONLY the per-device
//!   Mutex — the minted token carries pre-verified authority and re-checks
//!   nothing (see the tx_auth revocation contract for why a sink re-check is
//!   deferred to Phase I.3).
//! - Mint-path Weak upgrade: on process-driven send paths the sending PCB pins
//!   the namespace Arc, so the upgrade is never the last strong ref there; on
//!   the RX-reply path a last-ref `NetNamespace::Drop` after the upgrade is
//!   lock-safe because the NET_NS_BY_ID read guard is released before the
//!   upgraded Arc drops (Drop's NET_NS_BY_ID.write() cannot self-deadlock).
//! - Registry metadata accessors (`get_device_with_index`, `device_mac`,
//!   `device_index`, `device_tx_stats`) copy the Arc/numbers under the registry
//!   read lock and RELEASE it before any per-device Mutex is taken (never
//!   nested). `device_tx_stats` then takes the per-device Mutex for one
//!   coherent three-field snapshot; callers must not hold locks that rank
//!   below the per-device lock.
//! - R169-6 slice 2 (HOLD-UNTIL-CLOSE): a CHARGED `BindKind::Explicit` binding
//!   (explicit `bind(non-zero)`) is held until close. TCP enforces this via the
//!   five while-alive PURE-SKIP arms (`resolve_while_alive_teardown` — the kind
//!   peek is a pure read on the already-held L8 binding guard, NO further lock,
//!   and `SkipExplicit` performs NO inline/deferred uncharge, so the
//!   L8 > port_uncharge_pending > deferred-L5 contract above is unchanged);
//!   UDP enforces it BY CONSTRUCTION (no UDP while-alive remover exists). The
//!   PURE-SKIP applies ONLY while the owning socket is NOT closed — on the
//!   `is_closed()` terminal cleanup the Explicit binding is removed + enqueued
//!   like Ephemeral, and the kind-agnostic close() arm + dead-Weak sweep triad
//!   remain the reclaim safety nets. The bind-side Explicit charge gate also
//!   takes the L8 binding lock briefly to reap dead bindings BEFORE the L5
//!   charge (own block; guard dropped first) — same order, no new edge.
//! - The strong `Arc<SocketState>` owners are `sockets` AND a listener's
//!   `accept_queue` (udp_bindings/tcp_bindings/tcp_conns hold only Weak).
//!   Accept-queue children carry no charged send bytes (not yet accept()ed, so
//!   never tcp_send'd) and are uncharged via cleanup_tcp_connection at listener
//!   teardown; for every charge-bearing socket `sockets` is the last strong ref,
//!   so `impl Drop for SocketState` is the catch-all that uncharges the residual.
//!   `Drop`'s `self.tcp.get_mut()` is exclusive from `&mut self` regardless of
//!   strong_count. Do NOT introduce a long-lived strong owner that could carry a
//!   charge-bearing TCB past the close path.
//!
//! # SMP Migration Notes
//!
//! When enabling SMP, the following changes are required:
//!
//! 1. **Scheduler locks** become per-CPU run queues
//!    - Each CPU has its own READY_QUEUE and CURRENT_PROCESS
//!    - Load balancing requires cross-CPU lock acquisition
//!
//! 2. **Memory allocator** needs lock-free or partitioned design
//!    - BUDDY_ALLOCATOR should use per-CPU free lists
//!    - Consider lock-free allocator for hot paths
//!
//! 3. **Process table** remains global but with RCU-like access
//!    - Read mostly, write rarely pattern
//!
//! 4. **IRQ-safe locks** use IRQ disable + spin
//!    - `spin::Mutex` is NOT IRQ-safe by default
//!    - Wrap with `interrupts::without_interrupts(|| ...)`
//!
//! # Deadlock Prevention Checklist
//!
//! - [ ] Never hold locks across blocking operations (sleep, wait)
//! - [ ] Always acquire locks in documented order
//! - [ ] Use try_lock() with fallback for out-of-order cases
//! - [ ] Per-CPU data doesn't need locks (single owner)
//! - [ ] Disable IRQs when holding scheduler locks
//! - [ ] Document any lock order exceptions with justification
//!
//! # Example: Safe Lock Acquisition
//!
//! ```rust,ignore
//! // CORRECT: Acquire in order (Level 3 before Level 5)
//! fn schedule_process(pid: ProcessId) {
//!     let queue = READY_QUEUE.lock();  // Level 3
//!     let proc = PROCESS_TABLE.get(pid).lock();  // Level 5
//!     // ... use both ...
//!     drop(proc);  // Release Level 5
//!     drop(queue); // Release Level 3
//! }
//!
//! // INCORRECT: Would cause deadlock in SMP
//! fn bad_pattern(pid: ProcessId) {
//!     let proc = PROCESS_TABLE.get(pid).lock();  // Level 5
//!     let queue = READY_QUEUE.lock();  // Level 3 - WRONG ORDER!
//! }
//! ```

#![allow(dead_code)]

#[cfg(all(debug_assertions, feature = "lockdep_graph"))]
extern crate alloc;

use core::mem::ManuallyDrop;
use core::ops::{Deref, DerefMut};
use spin::Mutex as RawMutex;
use spin::MutexGuard as RawMutexGuard;
use spin::RwLock as RawRwLock;
use spin::RwLockReadGuard as RawRwLockReadGuard;
use spin::RwLockWriteGuard as RawRwLockWriteGuard;

/// Lock level enumeration for documentation and debugging
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum LockLevel {
    /// Level 1: Interrupt control (highest priority)
    IrqControl = 1,
    /// Level 2: Per-CPU data structures
    PerCpu = 2,
    /// Level 3: Scheduler locks
    Scheduler = 3,
    /// Level 4: Memory management locks
    Memory = 4,
    /// Level 5: Process/thread locks
    Process = 5,
    /// Level 6: VFS locks
    Vfs = 6,
    /// Level 7: IPC locks
    Ipc = 7,
    /// Level 8: Device/driver locks
    Device = 8,
    /// Level 9: Audit/security locks (lowest priority)
    Audit = 9,
}

impl LockLevel {
    /// Check if acquiring `target` lock is valid when holding `current`
    pub fn can_acquire_from(current: LockLevel, target: LockLevel) -> bool {
        // Can only acquire lower-priority (higher number) locks
        target > current
    }

    /// Get the name of this lock level
    pub fn name(self) -> &'static str {
        match self {
            LockLevel::IrqControl => "IRQ_CONTROL",
            LockLevel::PerCpu => "PER_CPU",
            LockLevel::Scheduler => "SCHEDULER",
            LockLevel::Memory => "MEMORY",
            LockLevel::Process => "PROCESS",
            LockLevel::Vfs => "VFS",
            LockLevel::Ipc => "IPC",
            LockLevel::Device => "DEVICE",
            LockLevel::Audit => "AUDIT",
        }
    }
}

// ============================================================================
// Lockdep: Lock Class Key
// ============================================================================

/// Identifier for a lock class (per lock type/site).
///
/// Lock classes are identified by a static string (typically the lock name).
/// Using classes instead of individual instances keeps the dependency graph small
/// and matches the documented lock ordering levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LockClassKey(pub &'static str);

impl LockClassKey {
    /// Create a new lock class key with the given name.
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    /// Get the name of this lock class.
    pub const fn name(self) -> &'static str {
        self.0
    }
}

/// Maximum depth of nested locks tracked in debug builds.
///
/// This is a reasonable limit - if you're holding more than 32 locks
/// simultaneously, something is likely wrong with the design.
pub const MAX_LOCK_DEPTH: usize = 32;

// ============================================================================
// Lockdep: LockdepMutex Wrapper
// ============================================================================

/// Lockdep-aware mutex wrapper around `spin::Mutex`.
///
/// In debug builds, this wrapper tracks lock acquisitions and validates
/// that lock ordering rules are followed. In release builds, it compiles
/// down to a plain `spin::Mutex` with no overhead.
///
/// # Example
///
/// ```rust,ignore
/// use sched::lock_ordering::{LockdepMutex, LockClassKey, LockLevel};
///
/// static MY_LOCK: LockdepMutex<u32> = LockdepMutex::new(
///     0,
///     LockClassKey::new("MY_LOCK"),
///     LockLevel::Scheduler,
/// );
///
/// fn example() {
///     let guard = MY_LOCK.lock();
///     // Use guard...
/// }
/// ```
pub struct LockdepMutex<T> {
    class: LockClassKey,
    level: LockLevel,
    inner: RawMutex<T>,
}

impl<T> LockdepMutex<T> {
    /// Create a new lockdep-tracked mutex.
    ///
    /// # Arguments
    ///
    /// * `value` - Initial value to store in the mutex
    /// * `class` - Lock class key for this mutex
    /// * `level` - Lock ordering level
    pub const fn new(value: T, class: LockClassKey, level: LockLevel) -> Self {
        Self {
            class,
            level,
            inner: RawMutex::new(value),
        }
    }

    /// Acquire the lock, checking for ordering violations.
    ///
    /// In debug builds, this validates that acquiring this lock doesn't
    /// violate the lock ordering hierarchy. In release builds, this is
    /// equivalent to `spin::Mutex::lock()`.
    ///
    /// # R71-3 FIX: IRQ Safety
    ///
    /// In debug builds, the entire check-lock-record sequence is wrapped in
    /// `without_interrupts()` to prevent IRQ handlers from acquiring locks
    /// in the window between check and record, which could cause ordering
    /// violations to go undetected.
    #[inline]
    pub fn lock(&self) -> LockdepMutexGuard<'_, T> {
        #[cfg(debug_assertions)]
        let guard = {
            // Pin this task to the current CPU while checking, spinning, and
            // holding the lock so per-CPU lockdep stack push/pop stays matched,
            // while keeping interrupts enabled during `self.inner.lock()` spin
            // so TLB shootdown IPIs from the lock holder can never deadlock.
            cpu_local::current_cpu().preempt_disable();
            lock_tracking::check_acquire(self.class, self.level);
            let g = self.inner.lock();
            lock_tracking::record_acquire(self.class, self.level);
            g
        };
        #[cfg(not(debug_assertions))]
        let guard = self.inner.lock();

        LockdepMutexGuard {
            lock: self,
            guard: ManuallyDrop::new(guard),
        }
    }

    /// Try to acquire the lock without blocking.
    ///
    /// Returns `None` if the lock is already held.
    ///
    /// Note: In debug builds, ordering validation happens BEFORE the lock
    /// attempt to avoid the case where we've already acquired the lock
    /// before detecting a violation.
    #[inline]
    pub fn try_lock(&self) -> Option<LockdepMutexGuard<'_, T>> {
        #[cfg(debug_assertions)]
        {
            cpu_local::current_cpu().preempt_disable();
            let acquired = x86_64::instructions::interrupts::without_interrupts(|| {
                if cpu_local::current_cpu().in_irq()
                    && !lock_tracking::irq_try_allowed(self.class, self.level)
                {
                    return None;
                }
                lock_tracking::check_acquire(self.class, self.level);
                self.inner.try_lock().map(|guard| {
                    lock_tracking::record_acquire(self.class, self.level);
                    LockdepMutexGuard {
                        lock: self,
                        guard: ManuallyDrop::new(guard),
                    }
                })
            });
            if acquired.is_none() {
                cpu_local::current_cpu().preempt_enable();
            }
            acquired
        }
        #[cfg(not(debug_assertions))]
        {
            self.inner.try_lock().map(|guard| LockdepMutexGuard {
                lock: self,
                guard: ManuallyDrop::new(guard),
            })
        }
    }

    /// Get a mutable reference to the underlying data.
    ///
    /// This requires exclusive access to the mutex, which is guaranteed
    /// by the `&mut self` reference.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.inner.get_mut()
    }

    /// Get the lock class key.
    #[inline]
    pub fn class(&self) -> LockClassKey {
        self.class
    }

    /// Get the lock level.
    #[inline]
    pub fn level(&self) -> LockLevel {
        self.level
    }
}

// Safety: LockdepMutex is Send+Sync if T is Send
unsafe impl<T: Send> Send for LockdepMutex<T> {}
unsafe impl<T: Send> Sync for LockdepMutex<T> {}

/// Guard returned by `LockdepMutex::lock()`.
///
/// When dropped, this guard releases the lock and updates the lockdep
/// tracking state. Uses `ManuallyDrop` to ensure proper ordering:
/// the lock is released first, then the tracking is updated.
pub struct LockdepMutexGuard<'a, T> {
    lock: &'a LockdepMutex<T>,
    guard: ManuallyDrop<RawMutexGuard<'a, T>>,
}

impl<'a, T> Drop for LockdepMutexGuard<'a, T> {
    fn drop(&mut self) {
        // Codex E.4 Fix: Release lock and update tracking with interrupts
        // disabled to prevent IRQ reentrancy from corrupting the lock stack.
        //
        // The correct order is:
        // 1. Disable interrupts
        // 2. Drop the underlying lock guard (releases the lock)
        // 3. Update the tracking stack
        // 4. Re-enable interrupts
        //
        // This ensures the tracking stack accurately reflects held locks
        // even if an IRQ fires during the drop sequence.
        #[cfg(debug_assertions)]
        {
            let class = self.lock.class;
            let level = self.lock.level;
            x86_64::instructions::interrupts::without_interrupts(|| {
                // Drop the underlying guard first (releases the lock)
                // Safety: We own the ManuallyDrop and will not use it again
                unsafe { ManuallyDrop::drop(&mut self.guard) };
                // Then update tracking
                lock_tracking::record_release(class, level);
            });
            cpu_local::current_cpu().preempt_enable();
        }
        #[cfg(not(debug_assertions))]
        {
            // In release mode, just drop the guard normally
            // Safety: We own the ManuallyDrop and will not use it again
            unsafe { ManuallyDrop::drop(&mut self.guard) };
        }
    }
}

impl<'a, T> Deref for LockdepMutexGuard<'a, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<'a, T> DerefMut for LockdepMutexGuard<'a, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

// ============================================================================
// Lockdep: RwLock Wrapper
// ============================================================================

/// Lockdep-aware reader/writer lock.
///
/// The scheduler's cpuset registry is read from scheduler paths while a
/// ready-queue/PCB lock may already be held.  Keeping it as a plain `spin::RwLock`
/// made that ordering invisible to lockdep.  This wrapper records both read and
/// write acquisitions under one class key, so a future mutation path cannot
/// silently introduce an ABBA edge.
pub struct LockdepRwLock<T> {
    class: LockClassKey,
    level: LockLevel,
    inner: RawRwLock<T>,
}

impl<T> LockdepRwLock<T> {
    pub const fn new(value: T, class: LockClassKey, level: LockLevel) -> Self {
        Self {
            class,
            level,
            inner: RawRwLock::new(value),
        }
    }

    #[inline]
    pub fn read(&self) -> LockdepRwLockReadGuard<'_, T> {
        #[cfg(debug_assertions)]
        let guard = {
            cpu_local::current_cpu().preempt_disable();
            lock_tracking::check_acquire(self.class, self.level);
            let guard = self.inner.read();
            lock_tracking::record_acquire(self.class, self.level);
            guard
        };
        #[cfg(not(debug_assertions))]
        let guard = self.inner.read();
        LockdepRwLockReadGuard {
            lock: self,
            guard: ManuallyDrop::new(guard),
        }
    }

    #[inline]
    pub fn try_read(&self) -> Option<LockdepRwLockReadGuard<'_, T>> {
        #[cfg(debug_assertions)]
        {
            cpu_local::current_cpu().preempt_disable();
            let acquired = x86_64::instructions::interrupts::without_interrupts(|| {
                if cpu_local::current_cpu().in_irq()
                    && !lock_tracking::irq_try_allowed(self.class, self.level)
                {
                    return None;
                }
                lock_tracking::check_acquire(self.class, self.level);
                self.inner.try_read().map(|guard| {
                    lock_tracking::record_acquire(self.class, self.level);
                    LockdepRwLockReadGuard {
                        lock: self,
                        guard: ManuallyDrop::new(guard),
                    }
                })
            });
            if acquired.is_none() {
                cpu_local::current_cpu().preempt_enable();
            }
            acquired
        }
        #[cfg(not(debug_assertions))]
        {
            self.inner.try_read().map(|guard| LockdepRwLockReadGuard {
                lock: self,
                guard: ManuallyDrop::new(guard),
            })
        }
    }

    #[inline]
    pub fn write(&self) -> LockdepRwLockWriteGuard<'_, T> {
        #[cfg(debug_assertions)]
        let guard = {
            cpu_local::current_cpu().preempt_disable();
            lock_tracking::check_acquire(self.class, self.level);
            let guard = self.inner.write();
            lock_tracking::record_acquire(self.class, self.level);
            guard
        };
        #[cfg(not(debug_assertions))]
        let guard = self.inner.write();
        LockdepRwLockWriteGuard {
            lock: self,
            guard: ManuallyDrop::new(guard),
        }
    }

    #[inline]
    pub fn try_write(&self) -> Option<LockdepRwLockWriteGuard<'_, T>> {
        #[cfg(debug_assertions)]
        {
            cpu_local::current_cpu().preempt_disable();
            let acquired = x86_64::instructions::interrupts::without_interrupts(|| {
                if cpu_local::current_cpu().in_irq()
                    && !lock_tracking::irq_try_allowed(self.class, self.level)
                {
                    return None;
                }
                lock_tracking::check_acquire(self.class, self.level);
                self.inner.try_write().map(|guard| {
                    lock_tracking::record_acquire(self.class, self.level);
                    LockdepRwLockWriteGuard {
                        lock: self,
                        guard: ManuallyDrop::new(guard),
                    }
                })
            });
            if acquired.is_none() {
                cpu_local::current_cpu().preempt_enable();
            }
            acquired
        }
        #[cfg(not(debug_assertions))]
        {
            self.inner.try_write().map(|guard| LockdepRwLockWriteGuard {
                lock: self,
                guard: ManuallyDrop::new(guard),
            })
        }
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.inner.get_mut()
    }
}

unsafe impl<T: Send> Send for LockdepRwLock<T> {}
unsafe impl<T: Send + Sync> Sync for LockdepRwLock<T> {}

pub struct LockdepRwLockReadGuard<'a, T> {
    lock: &'a LockdepRwLock<T>,
    guard: ManuallyDrop<RawRwLockReadGuard<'a, T>>,
}

impl<T> Drop for LockdepRwLockReadGuard<'_, T> {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        {
            let class = self.lock.class;
            let level = self.lock.level;
            x86_64::instructions::interrupts::without_interrupts(|| {
                unsafe { ManuallyDrop::drop(&mut self.guard) };
                lock_tracking::record_release(class, level);
            });
            cpu_local::current_cpu().preempt_enable();
        }
        #[cfg(not(debug_assertions))]
        unsafe {
            ManuallyDrop::drop(&mut self.guard);
        }
    }
}

impl<T> Deref for LockdepRwLockReadGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.guard
    }
}

pub struct LockdepRwLockWriteGuard<'a, T> {
    lock: &'a LockdepRwLock<T>,
    guard: ManuallyDrop<RawRwLockWriteGuard<'a, T>>,
}

impl<T> Drop for LockdepRwLockWriteGuard<'_, T> {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        {
            let class = self.lock.class;
            let level = self.lock.level;
            x86_64::instructions::interrupts::without_interrupts(|| {
                unsafe { ManuallyDrop::drop(&mut self.guard) };
                lock_tracking::record_release(class, level);
            });
            cpu_local::current_cpu().preempt_enable();
        }
        #[cfg(not(debug_assertions))]
        unsafe {
            ManuallyDrop::drop(&mut self.guard);
        }
    }
}

impl<T> Deref for LockdepRwLockWriteGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> DerefMut for LockdepRwLockWriteGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

// ============================================================================
// Lockdep: Per-CPU Lock Tracking (Debug Builds)
// ============================================================================

#[cfg(debug_assertions)]
pub mod lock_tracking {
    use super::{LockClassKey, LockLevel, MAX_LOCK_DEPTH};
    use core::cell::{Cell, UnsafeCell};
    use cpu_local::CpuLocal;

    /// Entry in the per-CPU lock stack.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct LockEntry {
        class: LockClassKey,
        level: LockLevel,
    }

    /// Per-CPU stack of currently held locks.
    ///
    /// This tracks the order in which locks are acquired on each CPU,
    /// enabling detection of lock ordering violations.
    struct LockStack {
        depth: Cell<usize>,
        entries: UnsafeCell<[Option<LockEntry>; MAX_LOCK_DEPTH]>,
    }

    // Safety: LockStack is per-CPU, only accessed with interrupts disabled
    unsafe impl Send for LockStack {}
    unsafe impl Sync for LockStack {}

    impl LockStack {
        const fn new() -> Self {
            Self {
                depth: Cell::new(0),
                entries: UnsafeCell::new([None; MAX_LOCK_DEPTH]),
            }
        }

        /// Get the topmost lock entry on the stack.
        fn top(&self) -> Option<LockEntry> {
            let depth = self.depth.get();
            if depth == 0 {
                None
            } else {
                // Safety: depth > 0, so entries[depth-1] was written
                unsafe { (*self.entries.get())[depth - 1] }
            }
        }

        /// Check whether an IRQ-context `try_*` acquisition can safely nest
        /// on top of locks currently held by an interrupted context on this CPU.
        fn allows_irq_try(&self, class: LockClassKey, level: LockLevel) -> bool {
            if self.depth.get() >= MAX_LOCK_DEPTH {
                return false;
            }
            match self.top() {
                None => true,
                Some(top) => top.class != class && LockLevel::can_acquire_from(top.level, level),
            }
        }

        /// Validate that acquiring the given lock doesn't violate ordering.
        fn validate(&self, class: LockClassKey, level: LockLevel) {
            if let Some(top) = self.top() {
                // Allow re-acquiring the same lock class (recursive locks)
                if top.class == class {
                    return;
                }
                // Check ordering: can only acquire lower-priority (higher number) locks
                if !LockLevel::can_acquire_from(top.level, level) {
                    panic!(
                        "Lockdep: ordering violation - holding {} ({:?}), trying to acquire {} ({:?})",
                        top.class.name(),
                        top.level,
                        class.name(),
                        level
                    );
                }
            }
        }

        /// Push a lock entry onto the stack.
        fn push(&self, entry: LockEntry) {
            let depth = self.depth.get();
            if depth >= MAX_LOCK_DEPTH {
                panic!("Lockdep: exceeded max lock depth {}", MAX_LOCK_DEPTH);
            }
            // Safety: depth < MAX_LOCK_DEPTH, so entries[depth] is valid
            unsafe {
                (*self.entries.get())[depth] = Some(entry);
            }
            self.depth.set(depth + 1);
        }

        /// Pop a lock entry from the stack.
        ///
        /// Validates that the released lock matches what was expected (LIFO order).
        fn pop(&self, expected: LockEntry) {
            let depth = self.depth.get();
            if depth == 0 {
                panic!(
                    "Lockdep: release {} ({:?}) with empty stack",
                    expected.class.name(),
                    expected.level
                );
            }
            let idx = depth - 1;
            // Safety: depth > 0, so entries[idx] was written
            let found = unsafe { (*self.entries.get())[idx] };
            if found != Some(expected) {
                panic!(
                    "Lockdep: release order mismatch - expected {} ({:?}), found {:?}",
                    expected.class.name(),
                    expected.level,
                    found.map(|e| (e.class.name(), e.level))
                );
            }
            // Safety: idx is valid
            unsafe {
                (*self.entries.get())[idx] = None;
            }
            self.depth.set(idx);
        }

        /// Get current stack depth (for testing).
        #[allow(dead_code)]
        fn len(&self) -> usize {
            self.depth.get()
        }

        /// Iterate over held locks in acquisition order.
        ///
        /// This is used by the dependency graph feature to record edges
        /// from all currently held locks to a newly acquired lock.
        #[cfg(feature = "lockdep_graph")]
        fn for_each_held<F: FnMut(LockEntry)>(&self, mut f: F) {
            let depth = self.depth.get();
            if depth == 0 {
                return;
            }
            // Safety: entries below depth are initialized when depth is increased
            let entries = unsafe { &*self.entries.get() };
            for idx in 0..depth {
                if let Some(entry) = entries[idx] {
                    f(entry);
                }
            }
        }
    }

    /// Per-CPU lock stack for tracking held locks.
    static HELD: CpuLocal<LockStack> = CpuLocal::new(LockStack::new);

    // ========================================================================
    // Optional Dependency Graph Tracking (debug builds + feature flag)
    // ========================================================================

    /// Lock dependency graph for cycle detection.
    ///
    /// This module implements directed graph tracking of lock acquisitions.
    /// An edge A → B means "lock A was held when lock B was acquired".
    /// If a cycle is detected (B already has a path to A), acquiring B while
    /// holding A would create a potential deadlock.
    #[cfg(feature = "lockdep_graph")]
    mod dep_graph {
        use super::{LockClassKey, LockEntry, LockStack};
        use alloc::collections::{BTreeMap, BTreeSet};
        use alloc::vec::Vec;
        use spin::{Mutex, MutexGuard, Once};

        /// The dependency graph storing edges between lock classes.
        struct DependencyGraph {
            /// Map from lock class to set of classes acquired while holding it
            edges: BTreeMap<LockClassKey, BTreeSet<LockClassKey>>,
        }

        impl DependencyGraph {
            fn new() -> Self {
                Self {
                    edges: BTreeMap::new(),
                }
            }

            /// Add a dependency edge: `from` was held when `to` was acquired.
            fn add_edge(&mut self, from: LockClassKey, to: LockClassKey) {
                self.edges.entry(from).or_default().insert(to);
            }

            /// Check if there's a path from `start` to `target` in the graph.
            ///
            /// Uses iterative DFS to avoid stack overflow on deep graphs.
            fn has_path(&self, start: LockClassKey, target: LockClassKey) -> bool {
                let mut stack = Vec::new();
                let mut visited = BTreeSet::new();
                stack.push(start);

                while let Some(node) = stack.pop() {
                    if !visited.insert(node) {
                        continue;
                    }

                    if node == target {
                        return true;
                    }

                    if let Some(children) = self.edges.get(&node) {
                        for &next in children {
                            if !visited.contains(&next) {
                                stack.push(next);
                            }
                        }
                    }
                }

                false
            }

            /// Check if adding edge `from` → `to` would create a cycle.
            ///
            /// A cycle would be created if `to` already has a path back to `from`.
            fn would_create_cycle(&self, from: LockClassKey, to: LockClassKey) -> bool {
                // If to → from already exists (directly or transitively), adding
                // from → to would create a cycle
                self.has_path(to, from)
            }
        }

        /// Global dependency graph protected by a spinlock.
        static GRAPH: Once<Mutex<DependencyGraph>> = Once::new();

        fn graph() -> MutexGuard<'static, DependencyGraph> {
            GRAPH
                .call_once(|| Mutex::new(DependencyGraph::new()))
                .lock()
        }

        /// Validate that acquiring `new_class` won't create a cycle with held locks.
        ///
        /// For each currently held lock, check if adding the dependency edge
        /// held_lock → new_class would create a cycle in the dependency graph.
        pub(super) fn validate_edges(stack: &LockStack, new_class: LockClassKey) {
            let graph = graph();
            stack.for_each_held(|entry| {
                if entry.class == new_class {
                    return; // recursive lock of same class is allowed
                }

                if graph.would_create_cycle(entry.class, new_class) {
                    panic!(
                        "Lockdep: dependency cycle detected! \
                         Acquiring '{}' while holding '{}' would create a deadlock path",
                        new_class.name(),
                        entry.class.name()
                    );
                }
            });
        }

        /// Record dependency edges from all held locks to the newly acquired lock.
        ///
        /// This builds the dependency graph over time as locks are acquired.
        pub(super) fn record_edges(stack: &LockStack, new_class: LockClassKey) {
            let mut graph = graph();
            stack.for_each_held(|entry| {
                if entry.class != new_class {
                    graph.add_edge(entry.class, new_class);
                }
            });
        }
    }

    /// Check if an IRQ-context `try_*` lock acquisition is safe on this CPU
    /// without violating lockdep ordering against locks held by the interrupted context.
    #[inline]
    pub fn irq_try_allowed(class: LockClassKey, level: LockLevel) -> bool {
        x86_64::instructions::interrupts::without_interrupts(|| {
            HELD.with(|stack| stack.allows_irq_try(class, level))
        })
    }

    /// Check lock ordering before acquiring.
    ///
    /// Called before actually acquiring the lock to detect potential violations.
    ///
    /// # Safety
    ///
    /// Uses `without_interrupts` to prevent IRQ handlers from corrupting
    /// the per-CPU lock stack during validation.
    ///
    /// # R72: Dependency Graph Integration
    ///
    /// When the `lockdep_graph` feature is enabled, this also validates that
    /// acquiring this lock won't create a cycle in the dependency graph.
    #[inline]
    pub fn check_acquire(class: LockClassKey, level: LockLevel) {
        x86_64::instructions::interrupts::without_interrupts(|| {
            HELD.with(|stack| {
                stack.validate(class, level);
                #[cfg(feature = "lockdep_graph")]
                dep_graph::validate_edges(stack, class);
            })
        });
    }

    /// Record that a lock was acquired.
    ///
    /// Called after successfully acquiring the lock.
    ///
    /// # Safety
    ///
    /// Uses `without_interrupts` to prevent IRQ handlers from corrupting
    /// the per-CPU lock stack during the push operation.
    ///
    /// # R72: Dependency Graph Integration
    ///
    /// When the `lockdep_graph` feature is enabled, this also records
    /// dependency edges from all currently held locks to the new lock.
    #[inline]
    pub fn record_acquire(class: LockClassKey, level: LockLevel) {
        x86_64::instructions::interrupts::without_interrupts(|| {
            HELD.with(|stack| {
                #[cfg(feature = "lockdep_graph")]
                dep_graph::record_edges(stack, class);
                stack.push(LockEntry { class, level })
            })
        });
    }

    /// Record that a lock was released.
    ///
    /// Called when the lock guard is dropped.
    ///
    /// # Safety
    ///
    /// Uses `without_interrupts` to prevent IRQ handlers from corrupting
    /// the per-CPU lock stack during the pop operation.
    #[inline]
    pub fn record_release(class: LockClassKey, level: LockLevel) {
        x86_64::instructions::interrupts::without_interrupts(|| {
            HELD.with(|stack| stack.pop(LockEntry { class, level }))
        });
    }

    /// Get the current lock stack depth (for testing/debugging).
    #[allow(dead_code)]
    pub fn current_depth() -> usize {
        x86_64::instructions::interrupts::without_interrupts(|| HELD.with(|stack| stack.len()))
    }
}

// ============================================================================
// Lockdep: No-op Implementation (Release Builds)
// ============================================================================

#[cfg(not(debug_assertions))]
pub mod lock_tracking {
    use super::{LockClassKey, LockLevel};

    #[inline(always)]
    pub fn check_acquire(_class: LockClassKey, _level: LockLevel) {}

    #[inline(always)]
    pub fn record_acquire(_class: LockClassKey, _level: LockLevel) {}

    #[inline(always)]
    pub fn record_release(_class: LockClassKey, _level: LockLevel) {}

    #[inline(always)]
    pub fn current_depth() -> usize {
        0
    }
}

// ============================================================================
// Convenience Macros
// ============================================================================

/// Macro to declare a lockdep-tracked static mutex.
///
/// # Example
///
/// ```rust,ignore
/// declare_lockdep_mutex!(MY_LOCK: u32 = 0, Scheduler);
/// ```
#[macro_export]
macro_rules! declare_lockdep_mutex {
    ($name:ident: $ty:ty = $init:expr, $level:ident) => {
        static $name: $crate::lock_ordering::LockdepMutex<$ty> =
            $crate::lock_ordering::LockdepMutex::new(
                $init,
                $crate::lock_ordering::LockClassKey::new(stringify!($name)),
                $crate::lock_ordering::LockLevel::$level,
            );
    };
}
