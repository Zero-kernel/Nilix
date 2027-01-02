//! Syscall family module: `net` (split from monolithic `syscall.rs`, N2.0a).

use super::*;

// ============================================================================
// Socket Wait Hooks Implementation (scheduler integration for net crate)
// ============================================================================

// R2: SocketWaiters is now a fixed `.bss` slot array (below) — no BTreeMap.

/// R2: the SocketWaiters registry is a FIXED, preallocated flat array of
/// `SOCKET_WAITER_SLOTS` slots living in `.bss` (inside the static
/// `SOCKET_WAITERS`), so it consumes ZERO heap and performs ZERO allocation under
/// the SOCKET_WAITERS spinlock — eliminating BOTH the unledgered-heap residual and
/// the alloc-under-spinlock hard-rule tension that the prior
/// `BTreeMap<_, VecDeque<_>>` carried (it allocated a node + deque per new waiter
/// under the lock, and an OOM there hit the alloc-error path on a recoverable
/// path). Decoupled from `STDIN_WAITERS` (`WAITER_REGISTRY_MAX_ENTRIES = 512`)
/// so raising socket waiters to 4,096 costs zero boot heap (224 KiB in `.bss`).
/// Number of independent hash shards partitioning `SOCKET_WAITERS` by
/// `queue_addr` (`#449` kc-socket-syscalls-6).
pub(super) const SOCKET_WAITER_SHARDS: usize = 64;

/// Fixed slots per shard (`64 * 128 = 8,192` total waiters, ~448 KiB in `.bss`,
/// zero boot heap and zero allocation under shard spinlocks).
pub(super) const SOCKET_WAITER_SLOTS_PER_SHARD: usize = 128;

/// Maximum slots a single non-root UID may occupy within any single shard
/// (`3/4` of shard capacity), preserving 32 slots per shard for other UIDs and
/// root so one user cannot crowd unrelated users into bounded timer fallback.
pub(super) const SOCKET_WAITER_SHARD_NON_ROOT_CAP: usize = 96;

/// Total capacity across all shards.
pub(super) const SOCKET_WAITER_SLOTS: usize = SOCKET_WAITER_SHARDS * SOCKET_WAITER_SLOTS_PER_SHARD;

/// Mix `queue_addr` into a shard index in `0..SOCKET_WAITER_SHARDS` using a
/// SplitMix64 finalizer so cache-line-aligned `WaitQueue` pointers distribute
/// uniformly across all 64 shards.
#[inline]
pub(super) const fn socket_waiter_shard_index(queue_addr: usize) -> usize {
    let mut x = queue_addr as u64;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as usize) & (SOCKET_WAITER_SHARDS - 1)
}

/// One fixed slot in a `SocketWaiterShard`. `Copy` and all-zero when empty
/// (`SLOT_OCCUPIED == 0`), so the whole sharded registry is a const-initializable
/// `.bss` value with zero heap backing and compact 56-byte slots.
const SLOT_OCCUPIED: u8 = 1 << 0;
const SLOT_HAS_DEADLINE: u8 = 1 << 1;
const SLOT_HAS_DEADLINE_MONO: u8 = 1 << 2;
const SLOT_IS_ROOT: u8 = 1 << 3;
/// High-resolution wait that ALSO accepts timer-tick expiry as a stalled-clock
/// backstop (used by sleepable block-I/O waits so a frozen `CLOCK_MONOTONIC`
/// source cannot stall the first wait quantum indefinitely).
const SLOT_TICK_FALLBACK: u8 = 1 << 4;

#[derive(Clone, Copy)]
pub(super) struct SocketWaiterSlot {
    pub(super) flags: u8,
    /// Host UID of the blocked task (`UNMAPPED_HOST_UID` if unmapped).
    /// Occupies existing struct padding before `queue_addr` (keeps size = 56B).
    pub(super) owner_uid: u32,
    pub(super) queue_addr: usize,
    pub(super) pid: ProcessId,
    pub(super) generation: u64,
    pub(super) deadline: u64,
    /// Optional nanosecond `CLOCK_MONOTONIC` deadline used when high-resolution
    /// LAPIC TSC-deadline hrtimers are active (eliminates 1 ms tick oversleep on
    /// `poll` / `epoll_wait` while never waking early).
    pub(super) deadline_mono: u64,
    /// Monotonic insertion order within this shard, for FIFO wake within a queue.
    pub(super) seq: u64,
}

impl SocketWaiterSlot {
    const EMPTY: SocketWaiterSlot = SocketWaiterSlot {
        flags: 0,
        owner_uid: 0,
        queue_addr: 0,
        pid: 0,
        generation: 0,
        deadline: 0,
        deadline_mono: 0,
        seq: 0,
    };

    #[inline]
    fn is_occupied(&self) -> bool {
        (self.flags & SLOT_OCCUPIED) != 0
    }

    #[inline]
    fn is_root(&self) -> bool {
        (self.flags & SLOT_IS_ROOT) != 0
    }

    #[inline]
    fn has_deadline(&self) -> bool {
        (self.flags & (SLOT_HAS_DEADLINE | SLOT_HAS_DEADLINE_MONO)) != 0
    }

    #[inline]
    fn deadline(&self) -> Option<u64> {
        if (self.flags & SLOT_HAS_DEADLINE) != 0 {
            Some(self.deadline)
        } else {
            None
        }
    }

    #[inline]
    fn deadline_mono(&self) -> Option<u64> {
        if (self.flags & SLOT_HAS_DEADLINE_MONO) != 0 {
            Some(self.deadline_mono)
        } else {
            None
        }
    }

    #[inline]
    fn has_tick_fallback(&self) -> bool {
        (self.flags & SLOT_TICK_FALLBACK) != 0
    }

    #[inline]
    fn set_deadlines_with_policy(
        &mut self,
        deadline: Option<u64>,
        deadline_mono: Option<u64>,
        tick_fallback: bool,
    ) {
        self.flags &= !(SLOT_HAS_DEADLINE | SLOT_HAS_DEADLINE_MONO | SLOT_TICK_FALLBACK);
        if let Some(d) = deadline {
            self.flags |= SLOT_HAS_DEADLINE;
            self.deadline = d;
        } else {
            self.deadline = 0;
        }
        if let Some(dm) = deadline_mono {
            self.flags |= SLOT_HAS_DEADLINE_MONO;
            self.deadline_mono = dm;
        } else {
            self.deadline_mono = 0;
        }
        if tick_fallback {
            self.flags |= SLOT_TICK_FALLBACK;
        }
    }
}

#[inline]
fn wait_deadline_expired_at(
    deadline: Option<u64>,
    deadline_mono: Option<u64>,
    tick_fallback: bool,
    current_ticks: u64,
    now_mono: u64,
) -> bool {
    if let Some(dl_mono) = deadline_mono {
        now_mono >= dl_mono || (tick_fallback && deadline.is_some_and(|dl| current_ticks >= dl))
    } else {
        deadline.is_some_and(|dl| current_ticks >= dl)
    }
}

#[inline]
fn wait_deadline_expired(
    deadline: Option<u64>,
    deadline_mono: Option<u64>,
    tick_fallback: bool,
) -> bool {
    wait_deadline_expired_at(
        deadline,
        deadline_mono,
        tick_fallback,
        crate::get_ticks(),
        crate::time::monotonic_ns(),
    )
}

/// One hash shard of the socket waiter registry (flat `.bss` slot array).
///
/// Uses the WaitQueue address as the queue identifier. Waiters on the same queue
/// always hash into the same shard and are woken in FIFO order (lowest `seq`
/// first). Strict leaf lock: callers pop PIDs under the shard lock and perform
/// `get_process` / `Process::lock()` AFTER dropping the shard lock and restoring
/// interrupts.
pub(super) struct SocketWaiterShard {
    pub(super) slots: [SocketWaiterSlot; SOCKET_WAITER_SLOTS_PER_SHARD],
    /// Live occupied slot count in this shard (enables O(1) empty fast paths).
    pub(super) active_count: usize,
    /// Number of occupied slots in this shard with a tick or monotonic deadline.
    pub(super) timed_count: usize,
    /// Exclusive upper index bound of all occupied slots (`0..high_water`).
    pub(super) high_water: usize,
    /// Conservative lower bound of tick-only deadlines in this shard (`0` = none).
    /// All-zero init keeps the entire sharded static in ELF `.bss`.
    pub(super) min_deadline_tick: u64,
    /// Conservative lower bound of monotonic deadlines in this shard (`0` = none).
    pub(super) min_deadline_mono: u64,
    /// Monotonic insertion sequence within this shard, for FIFO wake ordering.
    pub(super) next_seq: u64,
}

impl SocketWaiterShard {
    pub(super) const fn new() -> Self {
        SocketWaiterShard {
            slots: [SocketWaiterSlot::EMPTY; SOCKET_WAITER_SLOTS_PER_SHARD],
            active_count: 0,
            timed_count: 0,
            high_water: 0,
            min_deadline_tick: 0,
            min_deadline_mono: 0,
            // Zero-initialized so static `SOCKET_WAITERS` resides in ELF `.bss`
            // (0 bytes on disk); `add_or_refresh_waiter_mono` pre-increments before use.
            next_seq: 0,
        }
    }

    /// Heap-allocate a fresh `SocketWaiterShard` directly in zeroed memory for
    /// self-tests (~7 KiB, zero stack bloat).
    pub(super) fn new_boxed() -> alloc::boxed::Box<Self> {
        let mut uninit = alloc::boxed::Box::<Self>::new_uninit();
        // SAFETY: `SocketWaiterSlot::EMPTY` and all counters (including
        // `next_seq = 0`) are valid all-zero bit patterns.
        unsafe {
            core::ptr::write_bytes(uninit.as_mut_ptr(), 0, 1);
            uninit.assume_init()
        }
    }

    #[inline]
    fn note_deadlines_with_policy(
        &mut self,
        deadline: Option<u64>,
        deadline_mono: Option<u64>,
        tick_fallback: bool,
    ) {
        // High-res timed slots normally expire exclusively via `deadline_mono`;
        // tick-only slots expire via `deadline`. Slots with `tick_fallback`
        // (block I/O waits) arm BOTH hints so periodic timer ticks still wake a
        // waiter if `CLOCK_MONOTONIC` stalls.
        if let Some(dm) = deadline_mono {
            let clamped = dm.max(1);
            if self.min_deadline_mono == 0 || clamped < self.min_deadline_mono {
                self.min_deadline_mono = clamped;
            }
            if tick_fallback {
                if let Some(d) = deadline {
                    let clamped_tick = d.max(1);
                    if self.min_deadline_tick == 0 || clamped_tick < self.min_deadline_tick {
                        self.min_deadline_tick = clamped_tick;
                    }
                }
            }
        } else if let Some(d) = deadline {
            let clamped = d.max(1);
            if self.min_deadline_tick == 0 || clamped < self.min_deadline_tick {
                self.min_deadline_tick = clamped;
            }
        }
    }

    #[inline]
    fn clear_slot(&mut self, idx: usize) {
        if self.slots[idx].is_occupied() {
            let was_timed = self.slots[idx].has_deadline();
            self.slots[idx].flags = 0;
            self.active_count = self.active_count.saturating_sub(1);
            if was_timed {
                self.timed_count = self.timed_count.saturating_sub(1);
                if self.timed_count == 0 {
                    self.min_deadline_tick = 0;
                    self.min_deadline_mono = 0;
                }
            }
            if self.active_count == 0 {
                self.high_water = 0;
            } else if idx + 1 == self.high_water {
                let mut hw = idx;
                while hw > 0 && !self.slots[hw - 1].is_occupied() {
                    hw -= 1;
                }
                self.high_water = hw;
            }
        }
    }

    /// Add the current process to a wait queue, or refresh its generation and
    /// deadline if it is already queued (root-exempt test/internal wrapper).
    #[allow(dead_code)]
    pub(super) fn add_or_refresh_waiter(
        &mut self,
        queue_addr: usize,
        pid: ProcessId,
        generation: u64,
        deadline: Option<u64>,
    ) -> bool {
        self.add_or_refresh_waiter_mono(queue_addr, pid, generation, 0, true, deadline, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_or_refresh_waiter_mono(
        &mut self,
        queue_addr: usize,
        pid: ProcessId,
        generation: u64,
        owner_uid: u32,
        is_root: bool,
        deadline: Option<u64>,
        deadline_mono: Option<u64>,
    ) -> bool {
        self.add_or_refresh_waiter_with_policy(
            queue_addr,
            pid,
            generation,
            owner_uid,
            is_root,
            deadline,
            deadline_mono,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_or_refresh_waiter_with_policy(
        &mut self,
        queue_addr: usize,
        pid: ProcessId,
        generation: u64,
        owner_uid: u32,
        is_root: bool,
        deadline: Option<u64>,
        deadline_mono: Option<u64>,
        tick_fallback: bool,
    ) -> bool {
        let now_timed = deadline.is_some() || deadline_mono.is_some();
        // REFRESH arm: an existing (queue,pid) slot keeps its FIFO seq; only gen +
        // deadline are updated. Never consumes a new slot. Simultaneously track
        // `first_free` and per-UID occupancy in the same O(high_water <= 128) pass.
        let mut first_free: Option<usize> = None;
        let mut uid_slots: usize = 0;
        for (i, slot) in self.slots[..self.high_water].iter_mut().enumerate() {
            if slot.is_occupied() {
                if slot.queue_addr == queue_addr && slot.pid == pid {
                    let was_timed = slot.has_deadline();
                    slot.generation = generation;
                    slot.set_deadlines_with_policy(deadline, deadline_mono, tick_fallback);
                    match (was_timed, now_timed) {
                        (false, true) => {
                            self.timed_count += 1;
                            self.note_deadlines_with_policy(deadline, deadline_mono, tick_fallback);
                        }
                        (true, false) => {
                            self.timed_count = self.timed_count.saturating_sub(1);
                            if self.timed_count == 0 {
                                self.min_deadline_tick = 0;
                                self.min_deadline_mono = 0;
                            }
                        }
                        (true, true) => {
                            self.note_deadlines_with_policy(deadline, deadline_mono, tick_fallback);
                        }
                        (false, false) => {}
                    }
                    return true;
                }
                if !is_root && !slot.is_root() && slot.owner_uid == owner_uid {
                    uid_slots += 1;
                }
            } else if first_free.is_none() {
                first_free = Some(i);
            }
        }
        // Per-UID fairness guard: cap any single non-root UID at 3/4 of this
        // shard so other users and root retain guaranteed waiter slots even
        // under a single-queue or single-user flood (#449 kc-socket-syscalls-6).
        if !is_root && uid_slots >= SOCKET_WAITER_SHARD_NON_ROOT_CAP {
            return false;
        }
        // NEW-entry arm: claim the lowest free slot (reusing holes below high_water
        // first, then expanding high_water up to SOCKET_WAITER_SLOTS_PER_SHARD).
        let idx = if let Some(i) = first_free {
            i
        } else if self.high_water < self.slots.len() {
            let i = self.high_water;
            self.high_water = i + 1;
            i
        } else {
            return false;
        };
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        let mut slot = SocketWaiterSlot {
            flags: SLOT_OCCUPIED | if is_root { SLOT_IS_ROOT } else { 0 },
            owner_uid,
            queue_addr,
            pid,
            generation,
            deadline: 0,
            deadline_mono: 0,
            seq,
        };
        slot.set_deadlines_with_policy(deadline, deadline_mono, tick_fallback);
        self.slots[idx] = slot;
        self.active_count += 1;
        if now_timed {
            self.timed_count += 1;
            self.note_deadlines_with_policy(deadline, deadline_mono, tick_fallback);
        }
        true
    }

    /// Total occupied slots in this shard.
    pub(super) fn total_entries(&self) -> usize {
        self.active_count
    }

    /// Remove a specific process from a queue (on wakeup or timeout).
    ///
    /// When `expected` is `Some(gen)`, only the slot whose generation
    /// matches is cleared — a newer wait by the same PID is left intact. Returns
    /// true iff a slot was cleared.
    pub(super) fn remove_waiter(
        &mut self,
        queue_addr: usize,
        pid: ProcessId,
        expected: Option<u64>,
    ) -> bool {
        for i in 0..self.high_water {
            let slot = &self.slots[i];
            if slot.is_occupied()
                && slot.queue_addr == queue_addr
                && slot.pid == pid
                && expected.map_or(true, |e| slot.generation == e)
            {
                self.clear_slot(i);
                return true;
            }
        }
        false
    }

    /// Pop the oldest (lowest-seq) `(pid, generation)` waiter for `queue_addr`
    /// without acquiring `PROCESS_TABLE` or any `Process` lock.
    pub(super) fn pop_one(&mut self, queue_addr: usize) -> Option<(ProcessId, u64)> {
        if self.active_count == 0 {
            return None;
        }
        let mut best: Option<usize> = None;
        let mut best_seq = u64::MAX;
        for (i, slot) in self.slots[..self.high_water].iter().enumerate() {
            if slot.is_occupied() && slot.queue_addr == queue_addr && slot.seq < best_seq {
                best_seq = slot.seq;
                best = Some(i);
            }
        }
        let i = best?;
        let entry = (self.slots[i].pid, self.slots[i].generation);
        self.clear_slot(i);
        Some(entry)
    }

    /// Pop up to `out.len()` `(pid, generation)` waiters for `queue_addr`
    /// without acquiring `PROCESS_TABLE` or any `Process` lock.
    pub(super) fn pop_batch(&mut self, queue_addr: usize, out: &mut [(ProcessId, u64)]) -> usize {
        if self.active_count == 0 || out.is_empty() {
            return 0;
        }
        let mut count = 0usize;
        let limit = self.high_water;
        for i in 0..limit {
            if count >= out.len() {
                break;
            }
            if self.slots[i].is_occupied() && self.slots[i].queue_addr == queue_addr {
                out[count] = (self.slots[i].pid, self.slots[i].generation);
                count += 1;
                self.clear_slot(i);
            }
        }
        count
    }

    pub(super) fn peek_batch(
        &self,
        queue_addr: usize,
        out: &mut [(usize, ProcessId, u64)],
    ) -> (usize, bool) {
        if self.active_count == 0 || out.is_empty() {
            return (0, false);
        }
        let mut count = 0usize;
        let limit = self.high_water;
        for i in 0..limit {
            if self.slots[i].is_occupied() && self.slots[i].queue_addr == queue_addr {
                if count >= out.len() {
                    return (count, true);
                }
                out[count] = (i, self.slots[i].pid, self.slots[i].generation);
                count += 1;
            }
        }
        (count, false)
    }

    pub(super) fn clear_slot_if_matching(
        &mut self,
        idx: usize,
        queue_addr: usize,
        pid: ProcessId,
        generation: u64,
    ) {
        if idx < self.slots.len()
            && self.slots[idx].is_occupied()
            && self.slots[idx].queue_addr == queue_addr
            && self.slots[idx].pid == pid
            && self.slots[idx].generation == generation
        {
            self.clear_slot(idx);
        }
    }

    /// Check and wake timed-out waiters in this shard. Called from timer IRQ /
    /// hrtimer callback.
    ///
    /// Never calls `try_get_process()` for untimed or unexpired slots (`#449`
    /// kc-socket-syscalls-6). Recomputes exact `(min_deadline_tick, min_deadline_mono)`
    /// whenever the full shard scan completes within `budget`.
    pub(super) fn check_timeouts_with_lookup<F>(
        &mut self,
        current_ticks: u64,
        now_mono: u64,
        budget: &mut usize,
        mut lookup_proc: F,
    ) -> usize
    where
        F: FnMut(ProcessId) -> Option<Option<ProcessArc>>,
    {
        if self.timed_count == 0 {
            self.min_deadline_tick = 0;
            self.min_deadline_mono = 0;
            return 0;
        }
        let mut woken = 0usize;
        let mut next_min_tick = 0u64;
        let mut next_min_mono = 0u64;
        let mut completed_full_scan = true;

        let limit = self.high_water;
        for i in 0..limit {
            if *budget == 0 {
                completed_full_scan = false;
                break; // remaining caught on the next tick
            }
            if !self.slots[i].is_occupied() {
                continue;
            }
            let deadline = self.slots[i].deadline();
            let deadline_mono = self.slots[i].deadline_mono();
            let tick_fallback = self.slots[i].has_tick_fallback();
            if deadline.is_none() && deadline_mono.is_none() {
                continue;
            }
            let is_timeout = wait_deadline_expired_at(
                deadline,
                deadline_mono,
                tick_fallback,
                current_ticks,
                now_mono,
            );
            if !is_timeout {
                // Unexpired slot: skip `try_get_process` completely and fold
                // into the exact recomputed lower bound for this shard.
                if let Some(dl_mono) = deadline_mono {
                    let dm = dl_mono.max(1);
                    if next_min_mono == 0 || dm < next_min_mono {
                        next_min_mono = dm;
                    }
                    if tick_fallback {
                        if let Some(dl) = deadline {
                            let d = dl.max(1);
                            if next_min_tick == 0 || d < next_min_tick {
                                next_min_tick = d;
                            }
                        }
                    }
                } else if let Some(dl) = deadline {
                    let d = dl.max(1);
                    if next_min_tick == 0 || d < next_min_tick {
                        next_min_tick = d;
                    }
                }
                continue;
            }
            let pid = self.slots[i].pid;
            let generation = self.slots[i].generation;
            let mut cleared = false;
            // tri-state try_get_process — NEVER block PROCESS_TABLE in IRQ.
            // A contended table (None) is NOT "exited": leave the slot, retry next tick.
            match lookup_proc(pid) {
                None => {} // contended table — defer this slot
                // Process gone — clear membership; set NO marker.
                Some(None) => {
                    self.clear_slot(i);
                    cleared = true;
                }
                Some(Some(proc_arc)) => {
                    // try_lock BEFORE clearing. Contended -> leave the slot.
                    if let Some(mut proc) = proc_arc.try_lock() {
                        if proc.state == ProcessState::Blocked
                            && proc
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == generation
                        {
                            proc.socket_timeout_marker.store(
                                crate::process::pack_timeout_marker(generation),
                                core::sync::atomic::Ordering::Release,
                            );
                            proc.active_socket_wait_gen
                                .store(0, core::sync::atomic::Ordering::Release);
                            proc.enter_ready_at(current_ticks);
                        }
                        // Lock succeeded — clear our exact slot (woken or stale).
                        self.clear_slot(i);
                        cleared = true;
                    }
                }
            }
            if cleared {
                woken += 1;
                *budget -= 1;
            } else if let Some(dl_mono) = deadline_mono {
                let dm = dl_mono.max(1);
                if next_min_mono == 0 || dm < next_min_mono {
                    next_min_mono = dm;
                }
                if tick_fallback {
                    if let Some(dl) = deadline {
                        let d = dl.max(1);
                        if next_min_tick == 0 || d < next_min_tick {
                            next_min_tick = d;
                        }
                    }
                }
            } else if let Some(dl) = deadline {
                let d = dl.max(1);
                if next_min_tick == 0 || d < next_min_tick {
                    next_min_tick = d;
                }
            }
        }

        if self.timed_count == 0 {
            self.min_deadline_tick = 0;
            self.min_deadline_mono = 0;
        } else if completed_full_scan {
            self.min_deadline_tick = next_min_tick;
            self.min_deadline_mono = next_min_mono;
        }
        woken
    }

    pub(super) fn check_timeouts(
        &mut self,
        current_ticks: u64,
        now_mono: u64,
        budget: &mut usize,
    ) -> usize {
        self.check_timeouts_with_lookup(current_ticks, now_mono, budget, try_get_process)
    }

    /// R2: with the flat `.bss` slot array there are no BTreeMap nodes to
    /// free, so the former M4-1c deferred reap is a no-op. Retained (returning 0)
    /// only so external callers compile.
    #[allow(dead_code)]
    pub(super) fn reap_empty_queues(&mut self) -> usize {
        0
    }

    /// R2: no-op (see `reap_empty_queues`).
    #[allow(dead_code)]
    pub(super) fn drain_empty_queues(&mut self) {
        let _ = SOCKET_WAITER_CLEANUP_PENDING.swap(false, AtomicOrdering::AcqRel);
    }
}

/// Cache-line-aligned shard cell pairing an independent spinlock with lock-free
/// atomic deadline hints so `check_socket_timeouts` skips idle or unexpired
/// shards with zero lock acquisitions and zero false sharing across CPUs.
#[repr(align(64))]
pub(super) struct SocketWaiterShardCell {
    pub(super) lock: spin::Mutex<SocketWaiterShard>,
    pub(super) min_deadline_tick: core::sync::atomic::AtomicU64,
    pub(super) min_deadline_mono: core::sync::atomic::AtomicU64,
}

impl SocketWaiterShardCell {
    const fn new() -> Self {
        Self {
            lock: spin::Mutex::new(SocketWaiterShard::new()),
            min_deadline_tick: core::sync::atomic::AtomicU64::new(0),
            min_deadline_mono: core::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Mirror `shard`'s timed summary into lock-free atomics and update this
    /// shard's bit in `SOCKET_TIMED_SHARDS_MASK`. MUST be called while holding
    /// `self.lock`.
    #[inline]
    fn sync_hints(&self, shard: &SocketWaiterShard, shard_idx: usize) {
        self.min_deadline_tick.store(
            shard.min_deadline_tick,
            core::sync::atomic::Ordering::Release,
        );
        self.min_deadline_mono.store(
            shard.min_deadline_mono,
            core::sync::atomic::Ordering::Release,
        );
        let bit = 1u64 << shard_idx;
        if shard.timed_count > 0 {
            if (SOCKET_TIMED_SHARDS_MASK.load(core::sync::atomic::Ordering::Relaxed) & bit) == 0 {
                SOCKET_TIMED_SHARDS_MASK.fetch_or(bit, core::sync::atomic::Ordering::Release);
            }
        } else if (SOCKET_TIMED_SHARDS_MASK.load(core::sync::atomic::Ordering::Relaxed) & bit) != 0
        {
            SOCKET_TIMED_SHARDS_MASK.fetch_and(!bit, core::sync::atomic::Ordering::Release);
        }
    }
}

/// Sharded global socket waiter registry (64 independent `.bss` shards).
pub(super) static SOCKET_WAITERS: [SocketWaiterShardCell; SOCKET_WAITER_SHARDS] =
    [const { SocketWaiterShardCell::new() }; SOCKET_WAITER_SHARDS];

/// 64-bit lock-free summary mask where bit `s` is set iff shard `s` currently
/// holds at least one timed waiter (`timed_count > 0`). Only modified by the
/// holder of `SOCKET_WAITERS[s].lock`, so untimed waits/wakes never dirty any
/// global cache line and `check_socket_timeouts` skips idle systems in 1 load.
static SOCKET_TIMED_SHARDS_MASK: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Rotating start shard for `check_socket_timeouts` so a busy shard hitting the
/// per-tick wake budget cannot starve expired waiters in later shards.
static CHECK_TIMEOUT_SHARD_CURSOR: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

#[inline]
fn socket_waiter_shard_cell(queue_addr: usize) -> (usize, &'static SocketWaiterShardCell) {
    let idx = socket_waiter_shard_index(queue_addr);
    (idx, &SOCKET_WAITERS[idx])
}

#[inline]
fn socket_without_interrupts<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(target_os = "none"))]
    {
        f()
    }
}

#[inline]
fn remove_socket_waiter_irqsafe(queue_addr: usize, pid: ProcessId, expected: Option<u64>) -> bool {
    let (shard_idx, cell) = socket_waiter_shard_cell(queue_addr);
    socket_without_interrupts(|| {
        let mut shard = cell.lock.lock();
        let removed = shard.remove_waiter(queue_addr, pid, expected);
        if removed {
            cell.sync_hints(&shard, shard_idx);
        }
        removed
    })
}

/// lock-free hint that `check_timeouts` (timer IRQ) emptied at least one wait
/// queue, so `SocketWaiters.waiters` has empty BTreeMap nodes to reap in process
/// context. Set under the SOCKET_WAITERS lock (the IRQ holds it via try_lock); the
/// authoritative clear is the `swap(false)` under the same lock in
/// `drain_empty_queues`. The lock-free `load` in `drain_socket_waiter_cleanup` is
/// only a fast-path hint to avoid touching the hot SOCKET_WAITERS lock on every
/// reschedule when there is nothing to reap.
pub(super) static SOCKET_WAITER_CLEANUP_PENDING: AtomicBool = AtomicBool::new(false);

/// Interruptibility policy for [`KernelSocketWaitHooks::wait_impl`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SocketWaitMode {
    /// Ignore all signals until queue wake/close or timeout.
    Uninterruptible,
    /// Abort only on fatal kill / `wait_abort_locked` (`SIGKILL` / `exit_group` /
    /// `ExecHandoff`), keeping the task parked in `Blocked` across catchable or
    /// non-`SIGKILL` signals (Linux `TASK_KILLABLE`, e.g. `WAIT_KILLABLE_RECV`).
    Killable,
    /// Abort on fatal kill, deliverable signals, or ptrace stops (Linux `TASK_INTERRUPTIBLE`).
    Interruptible,
}

#[inline]
fn killable_abort_locked(proc: &crate::process::Process) -> bool {
    crate::process::wait_abort_locked(proc)
        || (proc.wait_pending_bits() & crate::signal::Signal::SIGKILL.bit()) != 0
}

/// Kernel implementation of SocketWaitHooks trait.
///
/// Provides true blocking waits with scheduler integration and timeout support.
pub struct KernelSocketWaitHooks;

impl KernelSocketWaitHooks {
    fn wait_impl(
        &self,
        queue: &net::WaitQueue,
        expected_epoch: Option<u64>,
        timeout_ns: Option<u64>,
        mode: SocketWaitMode,
    ) -> net::WaitOutcome {
        self.wait_impl_with_policy(queue, expected_epoch, timeout_ns, mode, false)
    }

    fn wait_impl_with_policy(
        &self,
        queue: &net::WaitQueue,
        expected_epoch: Option<u64>,
        timeout_ns: Option<u64>,
        mode: SocketWaitMode,
        tick_fallback: bool,
    ) -> net::WaitOutcome {
        if let Some(epoch) = expected_epoch {
            if queue.wake_epoch() != epoch {
                return net::WaitOutcome::Woken;
            }
        }
        // Resolve current ProcessArc ONCE with IF=1 so neither Phase 1 nor
        // Phase 3 ever acquires `PROCESS_TABLE.read()` under `without_interrupts`.
        let pid = match current_pid() {
            Some(p) => p,
            None => return net::WaitOutcome::NoProcess,
        };
        let Some(proc_arc) = get_process(pid) else {
            return net::WaitOutcome::NoProcess;
        };
        let principal = crate::resource_owner::resolve_effective_host_principal(&proc_arc);
        let owner_uid = principal
            .host_uid()
            .unwrap_or(mm::resource_ledger::UNMAPPED_HOST_UID);
        let is_root = principal.in_initial_user_ns && owner_uid == 0;

        // Calculate deadline in ticks (if timeout specified)
        // Timer tick is 1ms (time::on_timer_tick increments every millisecond)
        // Use checked_add to prevent overflow when user supplies
        // huge timeout values (e.g. u64::MAX). The previous (ns + NS_PER_TICK - 1)
        // expression wraps around for ns > u64::MAX - NS_PER_TICK + 1.
        const NS_PER_TICK: u64 = 1_000_000;
        let highres = crate::hrtimer::is_highres_active();
        let deadline_mono = if highres {
            timeout_ns.map(|ns| crate::time::monotonic_ns().saturating_add(ns))
        } else {
            None
        };
        let deadline = timeout_ns.map(|ns| {
            let current = crate::get_ticks();
            // Round up and add 1 tick so a timeout started late inside the current
            // 1ms tick window never expires earlier than `ns` on CLOCK_MONOTONIC.
            let ticks = ns.checked_add(NS_PER_TICK - 1).unwrap_or(u64::MAX) / NS_PER_TICK;
            current.saturating_add(ticks.max(1).saturating_add(1))
        });

        struct SocketHrTimerGuard(Option<crate::hrtimer::HrTimerId>);
        impl Drop for SocketHrTimerGuard {
            fn drop(&mut self) {
                if let Some(id) = self.0.take() {
                    let _ = crate::hrtimer::hrtimer_cancel(id);
                }
            }
        }
        fn socket_wait_hrtimer_cb(
            _id: crate::hrtimer::HrTimerId,
            _cpu: usize,
            _arg: u64,
        ) -> crate::hrtimer::HrTimerRestart {
            check_socket_timeouts();
            crate::request_resched_from_irq();
            crate::hrtimer::HrTimerRestart::NoRestart
        }
        let mut _hr_timer_guard = SocketHrTimerGuard(None);

        // Queue address as unique identifier
        let queue_addr = queue as *const _ as usize;

        // Dekker waiter guard: increment `queue.waiters` with `SeqCst` BEFORE
        // registering and checking `try_consume_wakeup()` / `wake_epoch()`, and
        // decrement on any return path so `wake_one`/`wake_all` can safely skip
        // `SOCKET_WAITERS` when zero waiters are active or arming on this queue.
        struct QueueWaiterGuard<'a>(&'a net::WaitQueue);
        impl Drop for QueueWaiterGuard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.dec_waiters();
            }
        }
        queue.inc_waiters();
        let _queue_waiter_guard = QueueWaiterGuard(queue);

        // Allocate this wait's globally-unique nonzero token BEFORE taking the
        // PCB lock so `active_socket_wait_gen` and `SOCKET_WAITERS` carry the
        // exact same token and leaf-popping wakers can reject stale / ABA wakes.
        let my_gen = crate::process::alloc_wait_seq();

        struct UninterruptibleWatchdogGuard {
            handle: Option<trace::watchdog::WatchdogHandle>,
            since_ms: u64,
        }
        impl UninterruptibleWatchdogGuard {
            fn enter_locked(handle: Option<trace::watchdog::WatchdogHandle>) -> Self {
                let since_ms = crate::time::monotonic_ns() / 1_000_000;
                if let Some(ref h) = handle {
                    let _ = trace::watchdog::enter_uninterruptible_wait(h, since_ms);
                }
                Self { handle, since_ms }
            }
            fn remark_locked(&self) {
                if let Some(ref h) = self.handle {
                    let _ = trace::watchdog::resume_uninterruptible_wait(h, self.since_ms);
                }
            }
        }
        impl Drop for UninterruptibleWatchdogGuard {
            fn drop(&mut self) {
                if let Some(ref h) = self.handle {
                    let _ = trace::watchdog::exit_uninterruptible_wait(
                        h,
                        crate::time::monotonic_ns() / 1_000_000,
                    );
                }
            }
        }

        // Phase 1: Stamp `active_socket_wait_gen` + `Blocked` BEFORE inserting
        // into `SOCKET_WAITERS` so `SOCKET_WAITERS` stays a strict leaf lock
        // (zero `PROCESS_TABLE` or `PCB` locks nested inside `SOCKET_WAITERS`
        // or `without_interrupts`). Nilix kernel mode is non-preemptive, so
        // publishing Blocked with IF=1 cannot schedule this CPU away before
        // the leaf registration below.
        let _unint_wd_guard = {
            let mut proc = proc_arc.lock();
            // Even an uninterruptible wait must never republish a terminal
            // PCB as Blocked, stamp its generation, or enqueue it for wakeup.
            if matches!(
                proc.state,
                crate::process::ProcessState::Zombie | crate::process::ProcessState::Terminated
            ) {
                return net::WaitOutcome::NoProcess;
            }
            debug_assert!(
                proc.socket_timeout_marker
                    .load(core::sync::atomic::Ordering::Relaxed)
                    == 0,
                "M4-1b: socket_timeout_marker not born-clean at wait entry"
            );
            proc.socket_timeout_marker
                .store(0, core::sync::atomic::Ordering::Relaxed);
            if mode == SocketWaitMode::Killable && killable_abort_locked(&proc) {
                proc.active_socket_wait_gen
                    .store(0, core::sync::atomic::Ordering::Release);
                return net::WaitOutcome::Interrupted;
            }
            if mode == SocketWaitMode::Interruptible
                && crate::signal::should_abort_pending_block(&proc)
            {
                proc.active_socket_wait_gen
                    .store(0, core::sync::atomic::Ordering::Release);
                drop(proc);
                match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                    super::ptrace::WaitPtraceAction::ContinueWait => {
                        return net::WaitOutcome::Woken;
                    }
                    super::ptrace::WaitPtraceAction::AbortToSyscallExit
                    | super::ptrace::WaitPtraceAction::None => {
                        return net::WaitOutcome::Interrupted;
                    }
                }
            }
            // Arm the watchdog BEFORE publishing `Blocked` under `proc.lock()`
            // so a concurrent wakeup cannot transition `Blocked -> Ready` and
            // pause the watchdog before it is armed.
            let wd_guard = UninterruptibleWatchdogGuard::enter_locked(
                if mode == SocketWaitMode::Uninterruptible {
                    proc.watchdog_handle
                } else {
                    None
                },
            );
            proc.active_socket_wait_gen
                .store(my_gen, core::sync::atomic::Ordering::Release);
            proc.enter_blocked_at(crate::get_ticks());
            wd_guard
        };

        let (immediate_woken, registry_full) = {
            let (shard_idx, cell) = socket_waiter_shard_cell(queue_addr);
            socket_without_interrupts(|| {
                let mut shard = cell.lock.lock();
                if !shard.add_or_refresh_waiter_with_policy(
                    queue_addr,
                    pid,
                    my_gen,
                    owner_uid,
                    is_root,
                    deadline,
                    deadline_mono,
                    tick_fallback,
                ) {
                    let woken = match expected_epoch {
                        Some(epoch) => queue.wake_epoch() != epoch,
                        None => queue.try_consume_wakeup(),
                    };
                    return (woken, !woken);
                }
                let woken = match expected_epoch {
                    Some(epoch) => queue.wake_epoch() != epoch,
                    None => queue.try_consume_wakeup(),
                };
                if woken {
                    shard.remove_waiter(queue_addr, pid, Some(my_gen));
                }
                cell.sync_hints(&shard, shard_idx);
                (woken, false)
            })
        };

        if registry_full || immediate_woken {
            {
                let mut proc = proc_arc.lock();
                if proc
                    .active_socket_wait_gen
                    .load(core::sync::atomic::Ordering::Relaxed)
                    == my_gen
                {
                    proc.active_socket_wait_gen
                        .store(0, core::sync::atomic::Ordering::Release);
                }
                if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                    proc.enter_running_at(crate::get_ticks());
                }
                proc.socket_timeout_marker
                    .store(0, core::sync::atomic::Ordering::Release);
            }
            if registry_full {
                return sleep_current_bounded_step_with_policy(
                    pid,
                    queue,
                    expected_epoch,
                    deadline,
                    deadline_mono,
                    mode,
                    tick_fallback,
                );
            }
            return net::WaitOutcome::Woken;
        }

        if let Some(dl_mono) = deadline_mono {
            let now_mono = crate::time::monotonic_ns();
            if now_mono < dl_mono {
                let rem_ns = dl_mono - now_mono;
                let slack_ns = (rem_ns / 10).min(crate::hrtimer::DEFAULT_TIMER_SLACK_NS);
                let cpu = cpu_local::current_cpu_id();
                if let Ok(id) = crate::hrtimer::hrtimer_start_on_cpu(
                    cpu,
                    dl_mono,
                    slack_ns,
                    socket_wait_hrtimer_cb,
                    0,
                    now_mono,
                ) {
                    _hr_timer_guard.0 = Some(id);
                }
            }
        }

        // Phase 2: Yield CPU and wait for wakeup
        crate::force_reschedule();

        // Phase 3: HLT loop waiting for interrupt (if no other process to run)
        // Track whether a pending kill or signal (not a normal wake/timeout/close)
        // ended the wait, so we can report Interrupted (EINTR) or consult ptrace below.
        let mut aborted_by_kill = false;
        let mut aborted_by_signal = false;
        let mut reblock_registry_full = false;
        loop {
            let snapshot = crate::wait_kick::snapshot();
            let mut reblocked = false;
            enum WaitStep {
                Break,
                ReblockUninterruptible,
                Continue,
            }

            let step = {
                let proc = proc_arc.lock();
                if mode == SocketWaitMode::Interruptible {
                    if crate::process::wait_abort_locked(&proc) {
                        drop(proc);
                        let _ = remove_socket_waiter_irqsafe(queue_addr, pid, Some(my_gen));
                        {
                            let mut proc = proc_arc.lock();
                            if proc
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == my_gen
                            {
                                proc.active_socket_wait_gen
                                    .store(0, core::sync::atomic::Ordering::Release);
                            }
                            if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                                proc.enter_running_at(crate::get_ticks());
                            }
                        }
                        aborted_by_kill = true;
                        WaitStep::Break
                    } else if crate::signal::should_abort_pending_block(&proc) {
                        drop(proc);
                        let _ = remove_socket_waiter_irqsafe(queue_addr, pid, Some(my_gen));
                        {
                            let mut proc = proc_arc.lock();
                            if proc
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == my_gen
                            {
                                proc.active_socket_wait_gen
                                    .store(0, core::sync::atomic::Ordering::Release);
                            }
                            if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                                proc.enter_running_at(crate::get_ticks());
                            }
                        }
                        aborted_by_signal = true;
                        WaitStep::Break
                    } else if proc.state != ProcessState::Blocked {
                        if proc
                            .active_socket_wait_gen
                            .load(core::sync::atomic::Ordering::Relaxed)
                            == my_gen
                        {
                            proc.active_socket_wait_gen
                                .store(0, core::sync::atomic::Ordering::Release);
                        }
                        drop(proc);
                        // Unconditionally clear our `(queue_addr, pid, my_gen)` waiter
                        // slot: untimed slots are not reaped by `check_socket_timeouts`,
                        // and either a consumed process signal or a contended
                        // `try_wake_*` can wake `proc.state` while leaving the slot live.
                        let _ = remove_socket_waiter_irqsafe(queue_addr, pid, Some(my_gen));
                        WaitStep::Break
                    } else {
                        WaitStep::Continue
                    }
                } else if mode == SocketWaitMode::Killable && killable_abort_locked(&proc) {
                    drop(proc);
                    let _ = remove_socket_waiter_irqsafe(queue_addr, pid, Some(my_gen));
                    {
                        let mut proc = proc_arc.lock();
                        if proc
                            .active_socket_wait_gen
                            .load(core::sync::atomic::Ordering::Relaxed)
                            == my_gen
                        {
                            proc.active_socket_wait_gen
                                .store(0, core::sync::atomic::Ordering::Release);
                        }
                        if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                            proc.enter_running_at(crate::get_ticks());
                        }
                    }
                    aborted_by_kill = true;
                    WaitStep::Break
                } else if proc.state != ProcessState::Blocked {
                    let timed_out_now =
                        wait_deadline_expired(deadline, deadline_mono, tick_fallback);
                    let genuine_wake = queue.is_closed()
                        || expected_epoch.is_some_and(|epoch| queue.wake_epoch() != epoch)
                        || timed_out_now
                        || proc
                            .socket_timeout_marker
                            .load(core::sync::atomic::Ordering::Acquire)
                            != 0
                        || matches!(proc.state, ProcessState::Zombie | ProcessState::Terminated);
                    if genuine_wake
                        && proc
                            .active_socket_wait_gen
                            .load(core::sync::atomic::Ordering::Relaxed)
                            == my_gen
                    {
                        proc.active_socket_wait_gen
                            .store(0, core::sync::atomic::Ordering::Release);
                    }
                    drop(proc);
                    if genuine_wake {
                        let removed = remove_socket_waiter_irqsafe(queue_addr, pid, Some(my_gen));
                        if timed_out_now
                            && removed
                            && !queue.is_closed()
                            && !expected_epoch.is_some_and(|epoch| queue.wake_epoch() != epoch)
                        {
                            proc_arc.lock().socket_timeout_marker.store(
                                crate::process::pack_timeout_marker(my_gen),
                                core::sync::atomic::Ordering::Release,
                            );
                        }
                        WaitStep::Break
                    } else {
                        WaitStep::ReblockUninterruptible
                    }
                } else {
                    WaitStep::Continue
                }
            };

            let should_continue = match step {
                WaitStep::Break => false,
                WaitStep::ReblockUninterruptible => {
                    // Publish `active_socket_wait_gen` + `Blocked` BEFORE re-arming `SOCKET_WAITERS`.
                    let abort_reblock = {
                        let mut proc2 = proc_arc.lock();
                        let kill_abort =
                            mode == SocketWaitMode::Killable && killable_abort_locked(&proc2);
                        if kill_abort
                            || proc2
                                .socket_timeout_marker
                                .load(core::sync::atomic::Ordering::Acquire)
                                != 0
                            || matches!(
                                proc2.state,
                                ProcessState::Zombie | ProcessState::Terminated
                            )
                        {
                            if proc2
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == my_gen
                            {
                                proc2
                                    .active_socket_wait_gen
                                    .store(0, core::sync::atomic::Ordering::Release);
                            }
                            if kill_abort {
                                if matches!(
                                    proc2.state,
                                    ProcessState::Blocked | ProcessState::Ready
                                ) {
                                    proc2.enter_running_at(crate::get_ticks());
                                }
                                aborted_by_kill = true;
                            }
                            true
                        } else {
                            // Re-arm BEFORE publishing `Blocked` under `proc2.lock()`
                            // so a racing waker cannot clear the watchdog first.
                            _unint_wd_guard.remark_locked();
                            proc2
                                .active_socket_wait_gen
                                .store(my_gen, core::sync::atomic::Ordering::Release);
                            proc2.enter_blocked_at(crate::get_ticks());
                            false
                        }
                    };
                    if abort_reblock {
                        let _ = remove_socket_waiter_irqsafe(queue_addr, pid, Some(my_gen));
                        false
                    } else {
                        let (full, wake_now, timed_out_reblock) = {
                            let (shard_idx, cell) = socket_waiter_shard_cell(queue_addr);
                            socket_without_interrupts(|| {
                                let mut shard = cell.lock.lock();
                                let inserted = shard.add_or_refresh_waiter_with_policy(
                                    queue_addr,
                                    pid,
                                    my_gen,
                                    owner_uid,
                                    is_root,
                                    deadline,
                                    deadline_mono,
                                    tick_fallback,
                                );
                                let reblock_expired =
                                    wait_deadline_expired(deadline, deadline_mono, tick_fallback);
                                let closed = queue.is_closed();
                                let epoch_moved =
                                    expected_epoch.is_some_and(|epoch| queue.wake_epoch() != epoch);
                                let wake_now = closed || epoch_moved || reblock_expired;
                                if !inserted {
                                    let timed_out_reblock =
                                        reblock_expired && !closed && !epoch_moved;
                                    return (!wake_now, wake_now, timed_out_reblock);
                                }
                                let removed = if wake_now {
                                    shard.remove_waiter(queue_addr, pid, Some(my_gen))
                                } else {
                                    false
                                };
                                let timed_out_reblock =
                                    reblock_expired && removed && !closed && !epoch_moved;
                                cell.sync_hints(&shard, shard_idx);
                                (false, wake_now, timed_out_reblock)
                            })
                        };
                        if full || wake_now {
                            let mut proc2 = proc_arc.lock();
                            if proc2
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == my_gen
                            {
                                proc2
                                    .active_socket_wait_gen
                                    .store(0, core::sync::atomic::Ordering::Release);
                            }
                            if timed_out_reblock {
                                proc2.socket_timeout_marker.store(
                                    crate::process::pack_timeout_marker(my_gen),
                                    core::sync::atomic::Ordering::Release,
                                );
                            }
                            if matches!(proc2.state, ProcessState::Blocked | ProcessState::Ready) {
                                proc2.enter_running_at(crate::get_ticks());
                            }
                            if full {
                                reblock_registry_full = true;
                            }
                            false
                        } else {
                            reblocked = true;
                            true
                        }
                    }
                }
                WaitStep::Continue => {
                    if queue.is_closed() {
                        let _ = remove_socket_waiter_irqsafe(queue_addr, pid, Some(my_gen));
                        {
                            let mut proc = proc_arc.lock();
                            if proc
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == my_gen
                            {
                                proc.active_socket_wait_gen
                                    .store(0, core::sync::atomic::Ordering::Release);
                            }
                            if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                                proc.enter_running_at(crate::get_ticks());
                            }
                        }
                        false
                    } else {
                        let expired_now =
                            wait_deadline_expired(deadline, deadline_mono, tick_fallback);
                        if expired_now {
                            let we_timed_out =
                                remove_socket_waiter_irqsafe(queue_addr, pid, Some(my_gen));
                            let mut proc = proc_arc.lock();
                            if proc
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == my_gen
                            {
                                proc.active_socket_wait_gen
                                    .store(0, core::sync::atomic::Ordering::Release);
                            }
                            if we_timed_out {
                                proc.socket_timeout_marker.store(
                                    crate::process::pack_timeout_marker(my_gen),
                                    core::sync::atomic::Ordering::Release,
                                );
                            }
                            if matches!(proc.state, ProcessState::Blocked | ProcessState::Ready) {
                                proc.enter_running_at(crate::get_ticks());
                            }
                            false
                        } else {
                            true
                        }
                    }
                }
            };

            if !should_continue {
                break;
            }

            if crate::process::blocked_wait_work_pending() {
                crate::process::run_blocked_wait_drains();
                if reblocked
                    || cpu_local::current_cpu()
                        .need_resched
                        .load(core::sync::atomic::Ordering::Acquire)
                    || crate::process::blocked_wait_work_pending()
                {
                    crate::force_reschedule();
                }
                continue;
            }
            if reblocked
                || cpu_local::current_cpu()
                    .need_resched
                    .load(core::sync::atomic::Ordering::Acquire)
            {
                crate::force_reschedule();
                continue;
            }

            // Adaptive pre-halt poll + Dekker-ordered halt with cross-CPU IPI
            // wakeup (avoids 1 ms timer-tick stalls on cross-CPU socket wakes).
            crate::wait_kick::halt_blocked_wait(snapshot);
            if crate::process::blocked_wait_work_pending() {
                crate::process::run_blocked_wait_drains();
            }
            if cpu_local::current_cpu()
                .need_resched
                .load(core::sync::atomic::Ordering::Acquire)
            {
                crate::force_reschedule();
            }
        }

        if reblock_registry_full {
            crate::process::consume_socket_timeout(pid, my_gen);
            return sleep_current_bounded_step_with_policy(
                pid,
                queue,
                expected_epoch,
                deadline,
                deadline_mono,
                mode,
                tick_fallback,
            );
        }

        // A pending-kill abort takes precedence over a coincident
        // close/timeout/wake — consume any stale timeout marker for THIS wait and
        // report Interrupted so the caller returns EINTR instead of re-parking.
        if aborted_by_kill {
            crate::process::consume_socket_timeout(pid, my_gen);
            return net::WaitOutcome::Interrupted;
        }
        if aborted_by_signal {
            crate::process::consume_socket_timeout(pid, my_gen);
            return match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                super::ptrace::WaitPtraceAction::ContinueWait => net::WaitOutcome::Woken,
                super::ptrace::WaitPtraceAction::AbortToSyscallExit
                | super::ptrace::WaitPtraceAction::None => net::WaitOutcome::Interrupted,
            };
        }

        // Determine outcome using timeout marker (fixes race between timer and wake)
        if queue.is_closed() {
            // Consume any stale timeout marker for THIS wait (R165-9: exact gen)
            crate::process::consume_socket_timeout(pid, my_gen);
            return net::WaitOutcome::Closed;
        }

        // Check if we were marked as timed out (by timer callback or inline check)
        if crate::process::consume_socket_timeout(pid, my_gen) {
            return net::WaitOutcome::TimedOut;
        }

        if mode == SocketWaitMode::Interruptible && super::ptrace::has_pending_ptrace_wait_stop(pid)
        {
            // Dequeue our exact `(queue_addr, pid, my_gen)` waiter BEFORE
            // parking for ptrace or returning so an abandoned wait never leaves
            // a stale slot on the socket wait queue.
            let _ = remove_socket_waiter_irqsafe(queue_addr, pid, Some(my_gen));
            {
                let proc = proc_arc.lock();
                if proc
                    .active_socket_wait_gen
                    .load(core::sync::atomic::Ordering::Relaxed)
                    == my_gen
                {
                    proc.active_socket_wait_gen
                        .store(0, core::sync::atomic::Ordering::Release);
                }
            }
            crate::process::consume_socket_timeout(pid, my_gen);
            match super::ptrace::maybe_handle_ptrace_stop_in_wait(pid) {
                super::ptrace::WaitPtraceAction::AbortToSyscallExit => {
                    return net::WaitOutcome::Interrupted;
                }
                super::ptrace::WaitPtraceAction::ContinueWait
                | super::ptrace::WaitPtraceAction::None => {}
            }
        }

        net::WaitOutcome::Woken
    }
}

impl net::SocketWaitHooks for KernelSocketWaitHooks {
    fn wait(&self, queue: &net::WaitQueue, timeout_ns: Option<u64>) -> net::WaitOutcome {
        self.wait_impl(queue, None, timeout_ns, SocketWaitMode::Interruptible)
    }

    fn wait_since(
        &self,
        queue: &net::WaitQueue,
        expected_epoch: u64,
        timeout_ns: Option<u64>,
    ) -> net::WaitOutcome {
        self.wait_impl(
            queue,
            Some(expected_epoch),
            timeout_ns,
            SocketWaitMode::Interruptible,
        )
    }

    fn wake_one(&self, queue: &net::WaitQueue) {
        if queue.has_waiters() {
            let queue_addr = queue as *const _ as usize;
            let (shard_idx, cell) = socket_waiter_shard_cell(queue_addr);
            let now = crate::get_ticks();
            loop {
                let entry = socket_without_interrupts(|| {
                    let mut shard = cell.lock.lock();
                    let p = shard.pop_one(queue_addr);
                    if p.is_some() {
                        cell.sync_hints(&shard, shard_idx);
                    }
                    p
                });
                let Some((pid, wait_gen)) = entry else {
                    break;
                };
                if let Some(proc_arc) = get_process(pid) {
                    let mut proc = proc_arc.lock();
                    if proc.state == ProcessState::Blocked
                        && proc
                            .active_socket_wait_gen
                            .load(core::sync::atomic::Ordering::Relaxed)
                            == wait_gen
                    {
                        proc.active_socket_wait_gen
                            .store(0, core::sync::atomic::Ordering::Release);
                        proc.enter_ready_at(now);
                        cpu_local::current_cpu()
                            .set_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
                        break;
                    }
                }
            }
            // P1-1: Never acquire L3 READY_QUEUE, allocate, or send APIC IPIs inside
            // the generic `SocketWaitHooks` callback because callers in `net` may
            // hold L8 socket spinlocks (`sock.operation_lock`) or Process locks
            // during teardown. `SCHED_FLAG_WAKE_PREEMPT` remains armed and is
            // flushed lock-free on syscall return / `reschedule_if_needed`.
        }
        let sid = queue.socket_id();
        if sid != 0 {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::InetSocket(sid));
        }
    }

    fn wake_all(&self, queue: &net::WaitQueue) {
        if queue.has_waiters() {
            let queue_addr = queue as *const _ as usize;
            let (shard_idx, cell) = socket_waiter_shard_cell(queue_addr);
            let now = crate::get_ticks();
            loop {
                let mut batch = [(0usize, 0u64); 64];
                let count = socket_without_interrupts(|| {
                    let mut shard = cell.lock.lock();
                    let n = shard.pop_batch(queue_addr, &mut batch);
                    if n > 0 {
                        cell.sync_hints(&shard, shard_idx);
                    }
                    n
                });
                if count == 0 {
                    break;
                }
                for &(pid, wait_gen) in &batch[..count] {
                    if let Some(proc_arc) = get_process(pid) {
                        let mut proc = proc_arc.lock();
                        if proc.state == ProcessState::Blocked
                            && proc
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == wait_gen
                        {
                            proc.active_socket_wait_gen
                                .store(0, core::sync::atomic::Ordering::Release);
                            proc.enter_ready_at(now);
                            cpu_local::current_cpu()
                                .set_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
                        }
                    }
                }
            }
        }
        let sid = queue.socket_id();
        if sid != 0 {
            crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::InetSocket(sid));
        }
    }

    fn get_ticks(&self) -> u64 {
        crate::get_ticks()
    }

    fn monotonic_ns(&self) -> u64 {
        crate::time::monotonic_ns()
    }

    fn realtime_ns(&self) -> u64 {
        crate::time::realtime_ns()
    }
}

/// Lock-free synchronous (`WF_SYNC`) single-waiter wake helper for AF_UNIX IPC
/// call sites that have already dropped all socket/ring/PCB locks in IF-on
/// process context.
pub(crate) fn wake_unix_queue_one_sync(queue: &net::WaitQueue) {
    queue.bump_wake_epoch();
    if queue.has_waiters() {
        let queue_addr = queue as *const _ as usize;
        let (shard_idx, cell) = socket_waiter_shard_cell(queue_addr);
        let now = crate::get_ticks();
        let mut woken_sync: Option<(ProcessId, u64)> = None;
        loop {
            let entry = x86_64::instructions::interrupts::without_interrupts(|| {
                let mut shard = cell.lock.lock();
                let p = shard.pop_one(queue_addr);
                if p.is_some() {
                    cell.sync_hints(&shard, shard_idx);
                }
                p
            });
            let Some((pid, wait_gen)) = entry else {
                break;
            };
            if let Some(proc_arc) = get_process(pid) {
                let mut proc = proc_arc.lock();
                if proc.state == ProcessState::Blocked
                    && proc
                        .active_socket_wait_gen
                        .load(core::sync::atomic::Ordering::Relaxed)
                        == wait_gen
                {
                    proc.active_socket_wait_gen
                        .store(0, core::sync::atomic::Ordering::Release);
                    let generation = proc.generation;
                    proc.enter_ready_at(now);
                    cpu_local::current_cpu()
                        .set_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
                    woken_sync = Some((pid, generation));
                    break;
                }
            }
        }
        if x86_64::instructions::interrupts::are_enabled() && !cpu_local::current_cpu().in_irq() {
            if let Some((pid, generation)) = woken_sync {
                crate::wait_kick::note_wake_affine_sync(pid, generation);
            }
            crate::scheduler_hook::flush_wake_kicks_or_preempt();
        }
    }
    let sid = queue.socket_id();
    if sid != 0 {
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::InetSocket(sid));
    }
}

/// Lock-free synchronous (`WF_SYNC`) wake-all helper for AF_UNIX IPC call sites
/// that have already dropped all socket/ring/PCB locks in IF-on process context.
pub(crate) fn wake_unix_queue_all_sync(queue: &net::WaitQueue) {
    queue.bump_wake_epoch();
    if queue.has_waiters() {
        let queue_addr = queue as *const _ as usize;
        let (shard_idx, cell) = socket_waiter_shard_cell(queue_addr);
        let now = crate::get_ticks();
        let mut woken_count = 0usize;
        let mut single_woken: Option<(ProcessId, u64)> = None;
        loop {
            let mut batch = [(0usize, 0u64); 64];
            let count = x86_64::instructions::interrupts::without_interrupts(|| {
                let mut shard = cell.lock.lock();
                let n = shard.pop_batch(queue_addr, &mut batch);
                if n > 0 {
                    cell.sync_hints(&shard, shard_idx);
                }
                n
            });
            if count == 0 {
                break;
            }
            for &(pid, wait_gen) in &batch[..count] {
                if let Some(proc_arc) = get_process(pid) {
                    let mut proc = proc_arc.lock();
                    if proc.state == ProcessState::Blocked
                        && proc
                            .active_socket_wait_gen
                            .load(core::sync::atomic::Ordering::Relaxed)
                            == wait_gen
                    {
                        proc.active_socket_wait_gen
                            .store(0, core::sync::atomic::Ordering::Release);
                        let generation = proc.generation;
                        proc.enter_ready_at(now);
                        cpu_local::current_cpu()
                            .set_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
                        woken_count += 1;
                        if woken_count == 1 {
                            single_woken = Some((pid, generation));
                        } else {
                            single_woken = None;
                        }
                    }
                }
            }
        }
        if x86_64::instructions::interrupts::are_enabled() && !cpu_local::current_cpu().in_irq() {
            if let Some((pid, generation)) = single_woken {
                crate::wait_kick::note_wake_affine_sync(pid, generation);
            }
            crate::scheduler_hook::flush_wake_kicks_or_preempt();
        }
    }
    let sid = queue.socket_id();
    if sid != 0 {
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::InetSocket(sid));
    }
}

/// Static instance of KernelSocketWaitHooks for registration.
pub(super) static KERNEL_SOCKET_WAIT_HOOKS: KernelSocketWaitHooks = KernelSocketWaitHooks;

#[cfg(test)]
static TEST_BOUNDED_STEP_AFTER_CONSUME_HOOK: spin::Mutex<Option<fn(&net::WaitQueue)>> =
    spin::Mutex::new(None);

/// Per-PCB bounded scheduler-timed sleep fallback used when a waiter shard is
/// full or a non-root UID hits its per-shard cap during a kernel wait (`#449`
/// kc-socket-syscalls-6).
///
/// Consumes zero global table slots and sleeps genuinely off the runqueue via
/// `Process::sleep_until_tick` in bounded slices (2 -> 4 -> 8 ticks, clamped to
/// `deadline`) until `queue` is closed, its `wake_epoch` advances, a signal/kill
/// interrupts the wait, or `deadline`/`deadline_mono` expires — never returning
/// a spurious `Woken` and never busy-spinning while runnable.
fn sleep_current_bounded_step(
    pid: ProcessId,
    queue: &net::WaitQueue,
    expected_epoch: Option<u64>,
    deadline: Option<u64>,
    deadline_mono: Option<u64>,
    mode: SocketWaitMode,
) -> net::WaitOutcome {
    sleep_current_bounded_step_with_policy(
        pid,
        queue,
        expected_epoch,
        deadline,
        deadline_mono,
        mode,
        false,
    )
}

fn sleep_current_bounded_step_with_policy(
    pid: ProcessId,
    queue: &net::WaitQueue,
    expected_epoch: Option<u64>,
    deadline: Option<u64>,
    deadline_mono: Option<u64>,
    mode: SocketWaitMode,
    tick_fallback: bool,
) -> net::WaitOutcome {
    struct BoundedSleepGuard {
        pid: ProcessId,
        mode: SocketWaitMode,
    }
    impl BoundedSleepGuard {
        fn arm(&self, wake_tick: u64) {
            let now = crate::get_ticks();
            let _ = crate::process::with_process_ref(self.pid, |proc_arc| {
                let proc = proc_arc.lock();
                match self.mode {
                    SocketWaitMode::Uninterruptible => proc.set_sleep_uninterruptible(true),
                    SocketWaitMode::Killable => proc.set_sleep_killable(true),
                    SocketWaitMode::Interruptible => {}
                }
                proc.set_sleep_until_tick_locked(wake_tick, now);
            });
            crate::process::note_sleep_wake_tick(cpu_local::current_cpu_id(), wake_tick);
        }

        fn disarm(&self) {
            let is_current = current_pid() == Some(self.pid);
            let now = crate::get_ticks();
            let _ = crate::process::with_process_ref(self.pid, |proc_arc| {
                let mut proc = proc_arc.lock();
                proc.clear_sleep_deadlines_locked(now);
                if self.mode != SocketWaitMode::Interruptible {
                    proc.clear_sleep_mode();
                }
                if is_current
                    && proc.on_cpu.load(core::sync::atomic::Ordering::Acquire)
                    && !proc.is_sleep_armed()
                    && matches!(
                        proc.state,
                        crate::process::ProcessState::Running | crate::process::ProcessState::Ready
                    )
                    && !proc.eevdf.is_exec_active()
                {
                    proc.arm_exec_clock_now();
                }
            });
        }
    }
    impl Drop for BoundedSleepGuard {
        fn drop(&mut self) {
            self.disarm();
        }
    }

    if queue.is_closed() {
        return net::WaitOutcome::Closed;
    }
    let fallback_epoch = match expected_epoch {
        Some(e) => {
            if queue.wake_epoch() != e {
                return net::WaitOutcome::Woken;
            }
            e
        }
        None => {
            // Snapshot `wake_epoch()` strictly BEFORE `try_consume_wakeup()` so
            // a wakeup arriving across `try_consume_wakeup()` cannot be missed
            // and strand an untimed waiter forever.
            let ep = queue.wake_epoch();
            if queue.try_consume_wakeup() {
                return net::WaitOutcome::Woken;
            }
            #[cfg(test)]
            if let Some(hook) = *TEST_BOUNDED_STEP_AFTER_CONSUME_HOOK.lock() {
                hook(queue);
            }
            ep
        }
    };
    let is_expired = |now_ticks: u64| -> bool {
        wait_deadline_expired_at(
            deadline,
            deadline_mono,
            tick_fallback,
            now_ticks,
            crate::time::monotonic_ns(),
        )
    };
    if is_expired(crate::get_ticks()) {
        return net::WaitOutcome::TimedOut;
    }

    let guard = BoundedSleepGuard { pid, mode };
    struct FallbackUninterruptibleGuard {
        handle: Option<trace::watchdog::WatchdogHandle>,
        since_ms: u64,
    }
    impl Drop for FallbackUninterruptibleGuard {
        fn drop(&mut self) {
            if let Some(ref h) = self.handle {
                let _ = trace::watchdog::exit_uninterruptible_wait(
                    h,
                    crate::time::monotonic_ns() / 1_000_000,
                );
            }
        }
    }
    let fallback_wd_handle = if mode == SocketWaitMode::Uninterruptible {
        let mut h = None;
        let _ = crate::process::with_process_ref(pid, |proc_arc| {
            h = proc_arc.lock().watchdog_handle;
        });
        h
    } else {
        None
    };
    let fallback_since_ms = crate::time::monotonic_ns() / 1_000_000;
    if let Some(ref h) = fallback_wd_handle {
        let _ = trace::watchdog::enter_uninterruptible_wait_bounded(
            h,
            fallback_since_ms,
            fallback_since_ms.saturating_add(2),
        );
    }
    let _fallback_wd_guard = FallbackUninterruptibleGuard {
        handle: fallback_wd_handle,
        since_ms: fallback_since_ms,
    };

    let mut slice_ticks: u64 = 2;
    loop {
        if queue.is_closed() {
            drop(guard);
            return net::WaitOutcome::Closed;
        }
        if queue.wake_epoch() != fallback_epoch {
            if expected_epoch.is_none() {
                let _ = queue.try_consume_wakeup();
            }
            drop(guard);
            return net::WaitOutcome::Woken;
        }
        match mode {
            SocketWaitMode::Uninterruptible => {}
            SocketWaitMode::Killable => {
                if crate::process::wait_should_abort(pid) || crate::signal::has_pending_sigkill(pid)
                {
                    drop(guard);
                    return net::WaitOutcome::Interrupted;
                }
            }
            SocketWaitMode::Interruptible => {
                if crate::process::wait_should_abort(pid)
                    || crate::signal::has_deliverable_signal(pid)
                {
                    drop(guard);
                    return net::WaitOutcome::Interrupted;
                }
            }
        }
        let now = crate::get_ticks();
        if is_expired(now) {
            drop(guard);
            return net::WaitOutcome::TimedOut;
        }
        let wake_tick = match deadline {
            Some(dl) => dl
                .min(now.saturating_add(slice_ticks))
                .max(now.saturating_add(1)),
            None => now.saturating_add(slice_ticks),
        };
        while crate::get_ticks() < wake_tick {
            if let Some(ref h) = _fallback_wd_guard.handle {
                let now_ms = crate::time::monotonic_ns() / 1_000_000;
                let rem_ms = wake_tick.saturating_sub(crate::get_ticks());
                let _ = trace::watchdog::resume_uninterruptible_wait_bounded(
                    h,
                    _fallback_wd_guard.since_ms,
                    now_ms.saturating_add(rem_ms),
                );
            }
            if queue.is_closed() {
                drop(guard);
                return net::WaitOutcome::Closed;
            }
            if queue.wake_epoch() != fallback_epoch {
                if expected_epoch.is_none() {
                    let _ = queue.try_consume_wakeup();
                }
                drop(guard);
                return net::WaitOutcome::Woken;
            }
            match mode {
                SocketWaitMode::Uninterruptible => {}
                SocketWaitMode::Killable => {
                    if crate::process::wait_should_abort(pid)
                        || crate::signal::has_pending_sigkill(pid)
                    {
                        drop(guard);
                        return net::WaitOutcome::Interrupted;
                    }
                }
                SocketWaitMode::Interruptible => {
                    if crate::process::wait_should_abort(pid)
                        || crate::signal::has_deliverable_signal(pid)
                    {
                        drop(guard);
                        return net::WaitOutcome::Interrupted;
                    }
                }
            }
            if is_expired(crate::get_ticks()) {
                drop(guard);
                return net::WaitOutcome::TimedOut;
            }
            guard.arm(wake_tick);
            crate::drain_and_force_reschedule();
            if queue.is_closed() {
                drop(guard);
                return net::WaitOutcome::Closed;
            }
            if queue.wake_epoch() != fallback_epoch {
                if expected_epoch.is_none() {
                    let _ = queue.try_consume_wakeup();
                }
                drop(guard);
                return net::WaitOutcome::Woken;
            }
            let cur_ticks = crate::get_ticks();
            if cur_ticks >= wake_tick || is_expired(cur_ticks) {
                break;
            }
            let snapshot = crate::wait_kick::snapshot();
            let abort_pending = match mode {
                SocketWaitMode::Uninterruptible => false,
                SocketWaitMode::Killable => {
                    crate::process::wait_should_abort(pid)
                        || crate::signal::has_pending_sigkill(pid)
                }
                SocketWaitMode::Interruptible => {
                    crate::process::wait_should_abort(pid)
                        || crate::signal::has_deliverable_signal(pid)
                }
            };
            if crate::get_ticks() < wake_tick
                && !abort_pending
                && !queue.is_closed()
                && queue.wake_epoch() == fallback_epoch
            {
                crate::wait_kick::halt_blocked_wait(snapshot);
            }
        }
        // Exponentially back off sleep slice (2 -> 4 -> 8 ticks) to minimize
        // wake overhead while keeping latency bounded.
        slice_ticks = (slice_ticks.saturating_mul(2)).min(8);
    }
}

/// Register socket wait hooks with the net crate.
///
/// Called during kernel initialization after process module is ready.
pub fn register_socket_hooks() {
    net::register_socket_wait_hooks(&KERNEL_SOCKET_WAIT_HOOKS);
}

/// Non-blocking, zero-allocation wake for a [`net::WaitQueue`].
///
/// Always bumps the queue's monotonic wake epoch (`SeqCst`), then uses strictly
/// `try_lock()` / `try_get_process()` to wake queued waiters without spinning
/// or re-entering blocking wait-key hooks. Returns `false` if any lock was
/// contended (leaving unwoken waiters registered for deferred retry).
pub(crate) fn try_wake_all_socket_waiters(queue: &net::WaitQueue) -> bool {
    queue.bump_wake_epoch();
    let mut all_ok = true;
    if queue.has_waiters() {
        let queue_addr = queue as *const _ as usize;
        let (shard_idx, cell) = socket_waiter_shard_cell(queue_addr);
        let now = crate::get_ticks();
        let mut batch = [(0usize, 0usize, 0u64); 64];
        let snap = x86_64::instructions::interrupts::without_interrupts(|| {
            let shard = cell.lock.try_lock()?;
            Some(shard.peek_batch(queue_addr, &mut batch))
        });
        let Some((count, truncated)) = snap else {
            return false;
        };
        if truncated {
            all_ok = false;
        }
        let mut cleared = [false; 64];
        let mut any_cleared = false;
        for i in 0..count {
            let (_slot_idx, pid, wait_gen) = batch[i];
            match crate::process::try_get_process(pid) {
                None => {
                    all_ok = false;
                }
                Some(None) => {
                    cleared[i] = true;
                    any_cleared = true;
                }
                Some(Some(proc_arc)) => {
                    if let Some(mut proc) = proc_arc.try_lock() {
                        if proc.state == ProcessState::Blocked
                            && proc
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == wait_gen
                        {
                            proc.active_socket_wait_gen
                                .store(0, core::sync::atomic::Ordering::Release);
                            proc.enter_ready_at(now);
                            cpu_local::current_cpu()
                                .set_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
                        }
                        cleared[i] = true;
                        any_cleared = true;
                    } else {
                        all_ok = false;
                    }
                }
            }
        }
        if any_cleared {
            let cleared_ok = x86_64::instructions::interrupts::without_interrupts(|| {
                let Some(mut shard) = cell.lock.try_lock() else {
                    return false;
                };
                for i in 0..count {
                    if cleared[i] {
                        let (slot_idx, pid, wait_gen) = batch[i];
                        shard.clear_slot_if_matching(slot_idx, queue_addr, pid, wait_gen);
                    }
                }
                cell.sync_hints(&shard, shard_idx);
                true
            });
            if !cleared_ok {
                all_ok = false;
            }
        }
    }
    let sid = queue.socket_id();
    if sid != 0 && !crate::wait_key::try_notify_wait_key(crate::wait_key::WaitKey::InetSocket(sid))
    {
        all_ok = false;
    }
    all_ok
}

/// Non-blocking, zero-allocation single-waiter wake for `EPOLLEXCLUSIVE` /
/// single-waiter `net::WaitQueue` wakes from deferred/softirq paths.
///
/// Always bumps the queue's monotonic wake epoch (`SeqCst`). Returns `false` if
/// any lock (`SOCKET_WAITERS`, `PROCESS_TABLE`, or a candidate PCB) contended so
/// the caller preserves its deferred retry obligation.
pub(crate) fn try_wake_one_socket_waiter(queue: &net::WaitQueue) -> bool {
    queue.bump_wake_epoch();
    let mut ok = true;
    if queue.has_waiters() {
        let queue_addr = queue as *const _ as usize;
        let (shard_idx, cell) = socket_waiter_shard_cell(queue_addr);
        let now = crate::get_ticks();
        let mut batch = [(0usize, 0usize, 0u64); 16];
        let snap = x86_64::instructions::interrupts::without_interrupts(|| {
            let shard = cell.lock.try_lock()?;
            Some(shard.peek_batch(queue_addr, &mut batch))
        });
        let Some((count, truncated)) = snap else {
            return false;
        };
        let mut cleared = [false; 16];
        let mut any_cleared = false;
        let mut woke_one = false;
        for i in 0..count {
            let (_slot_idx, pid, wait_gen) = batch[i];
            match crate::process::try_get_process(pid) {
                None => {
                    ok = false;
                    break;
                }
                Some(None) => {
                    cleared[i] = true;
                    any_cleared = true;
                }
                Some(Some(proc_arc)) => {
                    if let Some(mut proc) = proc_arc.try_lock() {
                        let was_waiting = proc.state == ProcessState::Blocked
                            && proc
                                .active_socket_wait_gen
                                .load(core::sync::atomic::Ordering::Relaxed)
                                == wait_gen;
                        if was_waiting {
                            proc.active_socket_wait_gen
                                .store(0, core::sync::atomic::Ordering::Release);
                            proc.enter_ready_at(now);
                            cpu_local::current_cpu()
                                .set_sched_pending_flag(cpu_local::SCHED_FLAG_WAKE_PREEMPT);
                            woke_one = true;
                        }
                        cleared[i] = true;
                        any_cleared = true;
                        if woke_one {
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if !woke_one && truncated {
            ok = false;
        }
        if any_cleared {
            let cleared_ok = x86_64::instructions::interrupts::without_interrupts(|| {
                let Some(mut shard) = cell.lock.try_lock() else {
                    return false;
                };
                for i in 0..count {
                    if cleared[i] {
                        let (slot_idx, pid, wait_gen) = batch[i];
                        shard.clear_slot_if_matching(slot_idx, queue_addr, pid, wait_gen);
                    }
                }
                cell.sync_hints(&shard, shard_idx);
                true
            });
            if !cleared_ok {
                ok = false;
            }
        }
    }
    let sid = queue.socket_id();
    if sid != 0 && !crate::wait_key::try_notify_wait_key(crate::wait_key::WaitKey::InetSocket(sid))
    {
        ok = false;
    }
    ok
}

/// Perform an epoch-aware uninterruptible wait on a [`net::WaitQueue`].
///
/// Unlike `net::WaitQueue::wait_since` (which aborts with `Interrupted` for
/// userspace socket syscalls when a deliverable handler signal is pending),
/// this helper transitions the caller into `ProcessState::Blocked` until
/// `queue` is notified or `timeout_ns` expires even while a signal is pending.
/// This prevents a `SCHED_FIFO` caller (e.g. `kthread_stop`, `Workqueue::flush`,
/// `Workqueue::cancel_work_sync`) with a pending handler signal from remaining
/// runnable and starving a lower-priority target thread on the same CPU.
pub(crate) fn wait_queue_uninterruptible_since(
    queue: &net::WaitQueue,
    expected_epoch: u64,
    timeout_ns: Option<u64>,
) -> net::WaitOutcome {
    if queue.is_closed() {
        return net::WaitOutcome::Closed;
    }
    if timeout_ns == Some(0) {
        return net::WaitOutcome::TimedOut;
    }
    if queue.wake_epoch() != expected_epoch {
        return net::WaitOutcome::Woken;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        KERNEL_SOCKET_WAIT_HOOKS.wait_impl(
            queue,
            Some(expected_epoch),
            timeout_ns,
            SocketWaitMode::Uninterruptible,
        )
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        queue.wait_since(expected_epoch, timeout_ns)
    }
}

/// Perform an epoch-aware `TASK_KILLABLE` wait on a [`net::WaitQueue`].
///
/// Parks the caller in `ProcessState::Blocked` while ignoring catchable and
/// non-`SIGKILL` signals (preventing busy-yield livelocks when a signal is
/// deferred under `SECCOMP_FILTER_FLAG_WAIT_KILLABLE_RECV`), waking only when
/// `queue` is notified/closed, `timeout_ns` expires, or a fatal `SIGKILL` /
/// `exit_group` / `ExecHandoff` abort arrives.
pub(crate) fn wait_queue_killable_since(
    queue: &net::WaitQueue,
    expected_epoch: u64,
    timeout_ns: Option<u64>,
) -> net::WaitOutcome {
    if queue.is_closed() {
        return net::WaitOutcome::Closed;
    }
    if timeout_ns == Some(0) {
        return net::WaitOutcome::TimedOut;
    }
    if queue.wake_epoch() != expected_epoch {
        return net::WaitOutcome::Woken;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        KERNEL_SOCKET_WAIT_HOOKS.wait_impl(
            queue,
            Some(expected_epoch),
            timeout_ns,
            SocketWaitMode::Killable,
        )
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        queue.wait_since(expected_epoch, timeout_ns)
    }
}

/// Perform an epoch-aware timed wait on a [`net::WaitQueue`] whose high-res
/// monotonic deadline is paired with an independent timer-tick fallback.
///
/// Used by sleepable block-I/O waits so a frozen `CLOCK_MONOTONIC` source
/// cannot hang the first wait quantum indefinitely before the block driver's
/// sleep budget can expire the request.
pub fn wait_queue_since_with_tick_fallback(
    queue: &net::WaitQueue,
    expected_epoch: u64,
    timeout_ns: u64,
) -> net::WaitOutcome {
    if queue.is_closed() {
        return net::WaitOutcome::Closed;
    }
    if timeout_ns == 0 {
        return net::WaitOutcome::TimedOut;
    }
    if queue.wake_epoch() != expected_epoch {
        return net::WaitOutcome::Woken;
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        KERNEL_SOCKET_WAIT_HOOKS.wait_impl_with_policy(
            queue,
            Some(expected_epoch),
            Some(timeout_ns),
            SocketWaitMode::Interruptible,
            true,
        )
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        queue.wait_since(expected_epoch, Some(timeout_ns))
    }
}

/// Kernel implementation of the per-cgroup ephemeral-port budget hooks.
///
/// Bridges the `net` crate (which cannot depend on `kernel_core::cgroup` — that
/// would be a dependency cycle) to `process::current_cgroup_id` +
/// `cgroup::try_charge_ports` / `cgroup::uncharge_ports`.
pub(super) struct KernelCgroupPortHooks;

impl net::CgroupPortHooks for KernelCgroupPortHooks {
    fn current_cgroup_id(&self) -> Option<u64> {
        // Returns None for non-process (kernel-thread / RX) callers; the net
        // side then treats the charge as cgid 0 (root / exempt).
        crate::process::current_cgroup_id()
    }

    fn try_charge_ports(&self, cgid: u64, n: u64) -> Result<(), ()> {
        crate::cgroup::try_charge_ports(cgid, n).map_err(|_| ())
    }

    fn uncharge_ports(&self, cgid: u64, n: u64) {
        crate::cgroup::uncharge_ports(cgid, n);
    }
}

/// Static instance of KernelCgroupPortHooks for registration.
pub(super) static KERNEL_CGROUP_PORT_HOOKS: KernelCgroupPortHooks = KernelCgroupPortHooks;

/// Register the per-cgroup ephemeral-port budget hooks with the net crate.
///
/// Called during kernel initialization alongside `register_socket_hooks`, after
/// the process module and cgroup registry are ready.
pub fn register_cgroup_port_hooks() {
    net::register_cgroup_port_hooks(&KERNEL_CGROUP_PORT_HOOKS);
}

/// Kernel implementation of the TX device-ownership
/// verification hook.
///
/// Bridges the net crate's namespace-gated TX device resolver (which cannot
/// depend on kernel_core — dependency cycle) to the NetNamespace device
/// registry: root (ns 0) owns all registered devices by default; a child
/// namespace owns exactly the devices added via `add_device` / `move_device`
/// (CAP_NET_ADMIN-gated). Unknown / destroyed namespace ids own nothing.
pub(super) struct KernelNetNsDeviceHooks;

impl net::NetNsDeviceHooks for KernelNetNsDeviceHooks {
    fn ns_quota_uid(&self, ns_id: u64) -> Option<u32> {
        crate::net_namespace::net_ns_quota_uid(ns_id)
    }

    fn ns_owns_device(&self, ns_id: u64, device_index: u32) -> bool {
        crate::net_namespace::net_ns_owns_device(ns_id, device_index)
    }

    fn device_ownership(&self, device_index: u32) -> Option<(u64, u64)> {
        crate::net_namespace::device_ownership_snapshot(device_index)
    }

    fn device_ownership_matches(
        &self,
        device_index: u32,
        expected_ns_id: u64,
        expected_gen: u64,
    ) -> bool {
        crate::net_namespace::device_ownership_matches(device_index, expected_ns_id, expected_gen)
    }

    fn device_tx_gate_open(&self, device_index: u32) -> bool {
        crate::net_namespace::device_tx_gate_open(device_index)
    }

    /// Hand the net crate namespace `ns_id`'s ARP cache.
    ///
    /// Unknown/destroyed namespace => `None` (fail-closed at the net-side
    /// callers: RX ARP drops, TX resolves to gateway only).
    ///
    /// Lock safety: `lookup_net_ns` releases the NET_NS_BY_ID read guard
    /// before returning, and the upgraded namespace Arc is dropped HERE,
    /// inside the closure — before this method returns. If that drop is the
    /// last reference, `NetNamespace::Drop` (NET_NS_BY_ID.write + net-crate
    /// leaf-lock drains) runs with no registry guard held; net-side callers
    /// invoke this hook before taking any ARP-cache lock, and TX send paths
    /// hold per-socket locks only while a live sending process pins the
    /// namespace (never the last reference) — the same envelope as
    /// `net_ns_owns_device` above.
    fn ns_arp_cache(
        &self,
        ns_id: u64,
    ) -> Option<alloc::sync::Arc<spin::Mutex<net::arp::ArpCache>>> {
        crate::net_namespace::lookup_net_ns(ns_id).map(|ns| ns.arp_cache())
    }

    /// D3 NETNS-CONFIG: hand the net crate namespace `ns_id`'s addressing.
    ///
    /// Root DELEGATES to `net::network_config()` — the global config IS the
    /// root namespace's addressing authority (no stored root copy exists,
    /// so root and the pre-registration fallback cannot drift; the existing
    /// root-only lazy eth0 MAC fill is reused unchanged). Children return
    /// their stored per-ns config; unknown / destroyed / unconfigured
    /// namespaces => `None` (fail-closed LinkDown at the TX acquisition).
    ///
    /// Lock safety: the net -> hook -> `net::network_config()` reentry
    /// takes only the NET_STATE config mutex (plus the device-registry read
    /// inside the lazy MAC fill) — leaf locks the TX path does not hold at
    /// config acquisition (the snapshot is acquired before any firewall /
    /// conntrack / ARP lock). The child arm copies a `Copy` snapshot under
    /// the namespace's own config mutex, and the upgraded namespace Arc
    /// drops before this method returns — the same teardown-safety envelope
    /// as `ns_arp_cache` above.
    fn ns_net_config(&self, ns_id: u64) -> Option<net::NetConfigSnapshot> {
        if ns_id == 0 {
            return crate::net_namespace::ROOT_NET_NAMESPACE
                .has_physical_eth0()
                .then(net::network_config);
        }
        crate::net_namespace::lookup_net_ns(ns_id).and_then(|ns| ns.net_config())
    }

    fn ns_route_lookup_v4(
        &self,
        ns_id: u64,
        dst: net::Ipv4Addr,
        our_ip: Option<net::Ipv4Addr>,
    ) -> Option<net::RouteLookupV4> {
        if ns_id == 0 {
            if !crate::net_namespace::ROOT_NET_NAMESPACE.has_physical_eth0() {
                return Some(net::root_lookup_v4_route_excluding_eth0(dst));
            }
            return net::root_lookup_v4_route(dst);
        }
        crate::net_namespace::lookup_net_ns(ns_id).map(|ns| ns.lookup_v4_route(dst, our_ip))
    }

    fn ns_eth0_is_up(&self, ns_id: u64) -> bool {
        if ns_id == 0 {
            return crate::net_namespace::ROOT_NET_NAMESPACE.eth0_is_up();
        }
        crate::net_namespace::lookup_net_ns(ns_id)
            .map(|ns| ns.eth0_is_up())
            .unwrap_or(false)
    }

    fn ns_eth0_mtu(&self, ns_id: u64) -> u32 {
        if ns_id == 0 {
            return net::root_eth0_mtu();
        }
        crate::net_namespace::lookup_net_ns(ns_id)
            .map(|ns| ns.eth0_mtu())
            .unwrap_or(net::DEFAULT_ETH_MTU)
    }
}

/// Static instance of KernelNetNsDeviceHooks for registration.
pub(super) static KERNEL_NETNS_DEVICE_HOOKS: KernelNetNsDeviceHooks = KernelNetNsDeviceHooks;

/// Register the TX device-ownership hooks with the net
/// crate. Called during kernel initialization (before userspace), so no child
/// netns can transmit before the ownership gate is live; pre-registration the
/// net-side gate admits only the root namespace (fail-closed).
pub fn register_netns_device_hooks() {
    net::register_netns_device_hooks(&KERNEL_NETNS_DEVICE_HOOKS);
}

/// Timer callback to check socket wait timeouts across sharded waiter tables.
///
/// Called from scheduler tick and hrtimer callbacks to wake processes whose
/// deadlines have expired. Visits ONLY shards with set bits in
/// `SOCKET_TIMED_SHARDS_MASK` whose lock-free `min_deadline_*` has expired,
/// skipping idle or unexpired shards with zero lock acquisitions (`#449`).
pub fn check_socket_timeouts() {
    let mask = SOCKET_TIMED_SHARDS_MASK.load(core::sync::atomic::Ordering::Acquire);
    if mask == 0 {
        return;
    }
    let current_ticks = crate::get_ticks();
    let now_mono = crate::time::monotonic_ns();
    const MAX_TIMEOUTS_PER_TICK: usize = 32;
    let mut budget = MAX_TIMEOUTS_PER_TICK;

    let start = CHECK_TIMEOUT_SHARD_CURSOR.load(core::sync::atomic::Ordering::Relaxed)
        & (SOCKET_WAITER_SHARDS - 1);
    let mut rot = mask.rotate_right(start as u32);
    let mut next_cursor = start;
    while rot != 0 && budget > 0 {
        let tz = rot.trailing_zeros() as usize;
        let shard_idx = (start + tz) & (SOCKET_WAITER_SHARDS - 1);
        rot &= rot - 1;
        next_cursor = (shard_idx + 1) & (SOCKET_WAITER_SHARDS - 1);

        let cell = &SOCKET_WAITERS[shard_idx];
        let min_tick = cell
            .min_deadline_tick
            .load(core::sync::atomic::Ordering::Acquire);
        let min_mono = cell
            .min_deadline_mono
            .load(core::sync::atomic::Ordering::Acquire);
        let maybe_expired =
            (min_tick != 0 && current_ticks >= min_tick) || (min_mono != 0 && now_mono >= min_mono);
        if !maybe_expired {
            continue;
        }
        // Use try_lock to avoid blocking in IRQ context.
        if let Some(mut shard) = cell.lock.try_lock() {
            shard.check_timeouts(current_ticks, now_mono, &mut budget);
            cell.sync_hints(&shard, shard_idx);
        }
    }
    CHECK_TIMEOUT_SHARD_CURSOR.store(next_cursor, core::sync::atomic::Ordering::Relaxed);
}

/// R2 no-op deferred cleanup retained so external scheduler hooks compile.
pub fn drain_socket_waiter_cleanup() {
    if SOCKET_WAITER_CLEANUP_PENDING.load(AtomicOrdering::Acquire) {
        let _ = SOCKET_WAITER_CLEANUP_PENDING.swap(false, AtomicOrdering::AcqRel);
    }
}

/// R2 / #449 self-test: sharded flat `.bss` `SocketWaiterShard` registry.
/// Drives a LOCAL `SocketWaiterShard` (~7 KiB boxed) — no global, no PROCESS_TABLE.
/// Pins add / refresh / generation-matched remove / per-UID non-root cap / capacity
/// refusal WITHOUT allocation and FIFO pop ordering.
pub fn run_socket_waiter_deferred_free_self_test() {
    let q1: usize = 0xFFFF_FFFF_8000_1000;
    let q2: usize = 0xFFFF_FFFF_8000_2000;

    let mut sw = SocketWaiterShard::new_boxed();

    // (1) ADD + occupancy count.
    assert!(sw.add_or_refresh_waiter(q1, 7, 1, None));
    assert!(sw.add_or_refresh_waiter(q1, 8, 1, None));
    assert!(sw.add_or_refresh_waiter(q2, 9, 1, None));
    assert!(
        sw.total_entries() == 3,
        "shard registry must hold 3 occupied slots"
    );

    // (2) REFRESH: an existing (queue,pid) updates gen/deadline WITHOUT a new slot.
    assert!(sw.add_or_refresh_waiter(q1, 7, 5, Some(42)));
    assert!(
        sw.total_entries() == 3,
        "refresh of an existing waiter must not consume a slot"
    );
    assert_eq!(sw.timed_count, 1);
    assert_eq!(sw.min_deadline_tick, 42);

    // (3) GENERATION-MATCHED remove: wrong gen is a no-op; exact gen clears the slot.
    assert!(
        !sw.remove_waiter(q1, 7, Some(999)),
        "wrong-generation remove must be a no-op (R165-9)"
    );
    assert!(
        sw.remove_waiter(q1, 7, Some(5)),
        "exact-generation remove must succeed"
    );
    assert!(sw.total_entries() == 2, "one slot cleared");
    assert_eq!(sw.timed_count, 0);
    assert_eq!(sw.min_deadline_tick, 0);

    // (4) UNCONDITIONAL remove (expected == None).
    assert!(sw.remove_waiter(q2, 9, None));
    assert!(sw.total_entries() == 1);
    // removing a gone entry is a no-op.
    assert!(!sw.remove_waiter(q2, 9, None));
    drop(sw);

    // (5) CAPACITY & PER-UID REFUSAL without allocation.
    let mut full = SocketWaiterShard::new_boxed();
    for i in 0..SOCKET_WAITER_SHARD_NON_ROOT_CAP {
        assert!(
            full.add_or_refresh_waiter_mono(0xDEAD_0000 + i, 1000 + i, 1, 1000, false, None, None),
            "non-root slot {i} below per-UID shard cap must be accepted"
        );
    }
    assert!(
        !full.add_or_refresh_waiter_mono(0xDEAD_9999, 9998, 1, 1000, false, None, None),
        "same non-root UID past per-UID shard cap must be refused"
    );
    // Another UID can still claim the remaining reserved slots in the same shard.
    for i in SOCKET_WAITER_SHARD_NON_ROOT_CAP..SOCKET_WAITER_SLOTS_PER_SHARD {
        assert!(
            full.add_or_refresh_waiter_mono(0xDEAD_0000 + i, 1000 + i, 1, 1001, false, None, None),
            "other UID slot {i} must still succeed in reserved tail"
        );
    }
    assert!(full.total_entries() == SOCKET_WAITER_SLOTS_PER_SHARD);
    assert!(
        !full.add_or_refresh_waiter(0xBEEF_0000, 9999, 1, None),
        "a NEW waiter past shard capacity must be refused (no allocation)"
    );
    assert!(
        full.add_or_refresh_waiter_mono(0xDEAD_0000, 1000, 2, 1000, false, Some(7), None),
        "a REFRESH of an existing waiter must still succeed at capacity"
    );
    drop(full);

    // (6) Leaf-only FIFO pop_one & pop_batch + high_water shrink.
    let mut fifo = SocketWaiterShard::new_boxed();
    assert!(fifo.add_or_refresh_waiter(q1, 10, 101, None));
    assert!(fifo.add_or_refresh_waiter(q1, 20, 102, None));
    assert!(fifo.add_or_refresh_waiter(q1, 30, 103, None));
    assert!(fifo.add_or_refresh_waiter(q2, 40, 104, None));
    assert_eq!(fifo.pop_one(q1), Some((10, 101)));
    let mut batch = [(0usize, 0u64); 4];
    assert_eq!(fifo.pop_batch(q1, &mut batch), 2);
    assert_eq!(&batch[..2], &[(20, 102), (30, 103)]);
    assert_eq!(fifo.pop_one(q2), Some((40, 104)));
    assert_eq!(fifo.total_entries(), 0);
    assert_eq!(fifo.high_water, 0);
}

/// U.S3-B: structural self-test for the generic `FileOps::cap_id()` accessor.
///
/// The fd→cap lifecycle (dup increment, close/exec/exit decrement) dispatches
/// through this trait method instead of per-type downcasts. A cap-BEARING
/// implementor that forgets the override silently falls back to the `None`
/// default — every decrement for its fds becomes a no-op and the cap leaks to
/// TableFull (the dev-v35 missing-override class). A green boot cannot catch
/// that, so each bearing type is pinned here. PURE: the fabricated socket_id
/// resolves to nothing in socket_table(), so clone/Drop side effects are
// ============================================================================
// Socket 系统调用 (Linux x86_64 ABI: 41/49/44/45)
// ============================================================================

/// Helper: Read sockaddr_in from user space with length validation.
pub(super) fn read_sockaddr_in(
    user: *const SockAddrIn,
    len: u32,
) -> Result<SockAddrIn, SyscallError> {
    const SOCKADDR_STORAGE_MAX: u32 = 128;
    if (len as i32) < 0 || len > SOCKADDR_STORAGE_MAX {
        return Err(SyscallError::EINVAL);
    }
    if user.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let need = core::mem::size_of::<SockAddrIn>() as u32;
    if len < need {
        return Err(SyscallError::EINVAL);
    }

    validate_user_ptr(user as *const u8, need as usize)?;

    let mut addr = SockAddrIn::default();
    // lint-repr-c-copy: allow (no-padding: SockAddrIn {u16,u16,[u8;4],[u8;8]} = 16 bytes; user→kernel)
    let addr_bytes = unsafe {
        core::slice::from_raw_parts_mut(
            &mut addr as *mut SockAddrIn as *mut u8,
            core::mem::size_of::<SockAddrIn>(),
        )
    };
    copy_from_user(addr_bytes, user as *const u8)?;
    Ok(addr)
}

/// Helper: Write sockaddr_in to user space with length tracking.
pub(super) fn write_sockaddr_in(
    addr: &SockAddrIn,
    user_addr: *mut SockAddrIn,
    user_len: *mut u32,
) -> Result<(), SyscallError> {
    if user_addr.is_null() {
        return Ok(()); // Nothing to write
    }
    if user_len.is_null() {
        // Linux requires a socklen_t pointer whenever the address output
        // pointer is non-null. Silently assuming 16 bytes would discard the
        // caller's object-boundary contract.
        return Err(SyscallError::EFAULT);
    }

    // Get user-provided buffer length
    validate_user_ptr_mut(user_len as *mut u8, core::mem::size_of::<u32>())?;
    let mut len_bytes = [0u8; 4];
    copy_from_user(&mut len_bytes, user_len as *const u8)?;
    let provided_len = u32::from_ne_bytes(len_bytes);
    if (provided_len as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }

    // lint-repr-c-copy: allow (no-padding: SockAddrIn {u16,u16,[u8;4],[u8;8]} = 16 bytes)
    let addr_bytes = unsafe {
        core::slice::from_raw_parts(
            addr as *const SockAddrIn as *const u8,
            core::mem::size_of::<SockAddrIn>(),
        )
    };

    let write_len = core::cmp::min(provided_len as usize, addr_bytes.len());
    if write_len > 0 {
        validate_user_ptr_mut(user_addr as *mut u8, write_len)?;
        copy_to_user(user_addr as *mut u8, &addr_bytes[..write_len])?;
    }

    // Write actual length back
    if !user_len.is_null() {
        let actual = (core::mem::size_of::<SockAddrIn>() as u32).to_ne_bytes();
        copy_to_user(user_len as *mut u8, &actual)?;
    }

    Ok(())
}

/// Read `struct sockaddr_in6` (28 bytes) from user space with length validation.
pub(super) fn read_sockaddr_in6(user: *const u8, len: u32) -> Result<SockAddrIn6, SyscallError> {
    const SOCKADDR_STORAGE_MAX: u32 = 128;
    if (len as i32) < 0 || len > SOCKADDR_STORAGE_MAX {
        return Err(SyscallError::EINVAL);
    }
    if user.is_null() {
        return Err(SyscallError::EFAULT);
    }
    let need = core::mem::size_of::<SockAddrIn6>() as u32;
    if len < need {
        return Err(SyscallError::EINVAL);
    }
    validate_user_ptr(user, need as usize)?;
    let mut raw = [0u8; 28];
    copy_from_user(&mut raw, user)?;
    let mut sin6_addr = [0u8; 16];
    sin6_addr.copy_from_slice(&raw[8..24]);
    Ok(SockAddrIn6 {
        sin6_family: u16::from_ne_bytes([raw[0], raw[1]]),
        sin6_port: u16::from_ne_bytes([raw[2], raw[3]]),
        sin6_flowinfo: u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]),
        sin6_addr,
        sin6_scope_id: u32::from_ne_bytes([raw[24], raw[25], raw[26], raw[27]]),
    })
}

#[inline]
fn encode_sockaddr_in6_bytes(addr: &SockAddrIn6) -> [u8; 28] {
    let mut raw = [0u8; 28];
    raw[0..2].copy_from_slice(&addr.sin6_family.to_ne_bytes());
    raw[2..4].copy_from_slice(&addr.sin6_port.to_ne_bytes());
    raw[4..8].copy_from_slice(&addr.sin6_flowinfo.to_ne_bytes());
    raw[8..24].copy_from_slice(&addr.sin6_addr);
    raw[24..28].copy_from_slice(&addr.sin6_scope_id.to_ne_bytes());
    raw
}

/// Write `struct sockaddr_in6` (28 bytes) to user space with length tracking.
pub(super) fn write_sockaddr_in6(
    addr: &SockAddrIn6,
    user_addr: *mut u8,
    user_len: *mut u32,
) -> Result<(), SyscallError> {
    if user_addr.is_null() {
        return Ok(());
    }
    if user_len.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr_mut(user_len as *mut u8, core::mem::size_of::<u32>())?;
    let mut len_bytes = [0u8; 4];
    copy_from_user(&mut len_bytes, user_len as *const u8)?;
    let provided_len = u32::from_ne_bytes(len_bytes);
    if (provided_len as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }

    let addr_bytes = encode_sockaddr_in6_bytes(addr);
    let write_len = core::cmp::min(provided_len as usize, addr_bytes.len());
    if write_len > 0 {
        validate_user_ptr_mut(user_addr, write_len)?;
        copy_to_user(user_addr, &addr_bytes[..write_len])?;
    }
    let actual = (addr_bytes.len() as u32).to_ne_bytes();
    copy_to_user(user_len as *mut u8, &actual)?;
    Ok(())
}

/// True when `socket` is an `AF_INET6` socket connected to a native IPv6 peer
/// (i.e., not an IPv4-mapped `::ffff:a.b.c.d` peer).
#[inline]
fn is_native_v6_peer(socket: &net::SocketState) -> bool {
    socket.domain == net::SocketDomain::Inet6
        && socket
            .remote_ip6()
            .map(net::Ipv6Addr)
            .is_some_and(|a| a.to_ipv4_mapped().is_none() && !a.is_unspecified())
}

/// Helper: Get socket handle from fd_table.
pub(super) fn socket_handle_from_fd(fd: i32) -> Result<(cap::CapId, u64, bool), SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;
    let proc = process.lock();
    let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
    let socket = fd_obj
        .as_any()
        .downcast_ref::<SocketFile>()
        .ok_or(SyscallError::ENOTSOCK)?;
    let state = net::socket_table()
        .get(socket.socket_id)
        .ok_or(SyscallError::EBADF)?;
    Ok((
        socket.cap_id_val(),
        socket.socket_id,
        state.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK != 0,
    ))
}

/// Helper: Resolve socket state from handle.
///
/// # Security
/// Enforces network namespace isolation: a process can only access sockets
/// that belong to its current network namespace. This prevents a process
/// from using sockets inherited from a parent namespace after calling
/// clone(CLONE_NEWNET) or setns().
pub(super) fn resolve_socket(
    cap_id: cap::CapId,
    socket_id: u64,
) -> Result<(cap::CapEntry, net::SocketArc), SyscallError> {
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // Extract capability entry and net namespace ID under the process lock,
    // then drop the lock before any external lookups. Previously, current_net_ns_id()
    // was called while holding process.lock(), which re-acquired the same non-reentrant
    // Process mutex via PROCESS_TABLE → slot.lock() → deterministic self-deadlock on
    // every socket operation (bind, listen, accept, connect, sendto, recvfrom, shutdown).
    let (entry, caller_ns_id) = {
        let proc = process.lock();

        // Lookup capability entry
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;

        // Verify it's a socket with matching ID
        match &entry.object {
            cap::CapObject::Socket(ref h) if h.socket_id == socket_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }

        // Read net_ns ID directly from the locked Process struct instead of calling
        // current_net_ns_id() which would re-enter PROCESS_TABLE and deadlock.
        let ns_id = proc.net_ns.id();

        (entry, ns_id)
    };
    // Process lock released — safe for external lookups

    // Get socket state from socket_table
    let sock = net::socket_table()
        .get(socket_id)
        .ok_or(SyscallError::EBADF)?;

    // Enforce network namespace isolation.
    // A process that has entered a different network namespace (via clone/setns)
    // must not be able to use sockets from its previous namespace.
    // This prevents container escape via inherited socket capabilities.
    if sock.net_ns_id != caller_ns_id {
        // Socket belongs to a different namespace - deny access
        return Err(SyscallError::EACCES);
    }

    Ok((entry, sock))
}

/// All fallible per-process resources required to publish one
/// socket-backed descriptor. None of these fields exposes a capability, fd, or
/// SocketFile until `commit`; dropping the bundle is an exact rollback.
pub(super) struct PreparedSocketPublication<'a> {
    pub(super) descriptor: crate::process::PreparedFileDescriptor<SocketFile>,
    pub(super) fd_reservation: FdPublicationReservation,
    pub(super) capability: AuthorizedCapReservation<'a>,
    pub(super) net_ns_id: cap::NamespaceId,
    pub(super) owner_host_uid: Option<u32>,
}

impl PreparedSocketPublication<'_> {
    #[inline]
    pub(super) fn process_context(&self) -> &lsm::ProcessCtx {
        self.capability.process_context()
    }

    #[inline]
    pub(super) fn net_ns_id(&self) -> cap::NamespaceId {
        self.net_ns_id
    }

    /// Publish the capability and descriptor through resources that were fully
    /// reserved before any socket-table creation or accept-queue dequeue.
    pub(super) fn commit(
        self,
        cap_entry: cap::CapEntry,
        socket: &net::SocketArc,
        nonblocking: bool,
    ) -> (i32, cap::CapId) {
        let Self {
            descriptor,
            fd_reservation,
            capability,
            net_ns_id: _,
            owner_host_uid: _,
        } = self;
        socket.set_file_status_flags(if nonblocking {
            crate::process::FILE_STATUS_NONBLOCK
        } else {
            0
        });
        let cap_id = capability.cap_id();
        let grant = capability.install(cap_entry);
        let desc = descriptor.finalize(SocketFile::new(cap_id, socket.id));
        let fd = match fd_reservation.install(desc) {
            Ok(fd) => fd,
            Err(_desc) => {
                panic!("RF180-37: prepared socket FD publication invariant failed")
            }
        };
        let audited_cap_id = grant.audit();
        debug_assert_eq!(cap_id, audited_cap_id);
        (fd, cap_id)
    }
}

/// Structural ordering primitive for socket(). A failed preflight
/// cannot invoke `publish`; a publication failure drops the unpublished
/// resource bundle through ordinary RAII.
pub(super) fn socket_publish_after_preflight<P, S, E>(
    preflight: impl FnOnce() -> Result<P, E>,
    publish: impl FnOnce(&P) -> Result<S, E>,
) -> Result<(P, S), E> {
    let prepared = preflight()?;
    let published = publish(&prepared)?;
    Ok((prepared, published))
}

pub(super) enum AcceptPublicationAttempt<P, C> {
    NotReady,
    LostRace,
    Ready { prepared: P, child: C },
}

/// non-consuming readiness -> full publication preflight -> atomic
/// recheck/pop. A resource failure returns before `pop`; a competing acceptor
/// that wins after the readiness snapshot yields `LostRace` and drops every
/// reservation before the caller retries.
pub(super) fn accept_after_preflight<P, C, E>(
    ready: bool,
    preflight: impl FnOnce() -> Result<P, E>,
    pop: impl FnOnce() -> Result<Option<C>, E>,
) -> Result<AcceptPublicationAttempt<P, C>, E> {
    if !ready {
        return Ok(AcceptPublicationAttempt::NotReady);
    }
    let prepared = preflight()?;
    match pop()? {
        Some(child) => Ok(AcceptPublicationAttempt::Ready { prepared, child }),
        None => Ok(AcceptPublicationAttempt::LostRace),
    }
}

pub(super) fn emit_cap_allocate_audit(proc_ctx: &lsm::ProcessCtx, cap_id: cap::CapId) {
    if !audit::is_active() {
        return;
    }
    let cap_raw = proc_ctx.cap.map(|c| c.raw());
    let subject = if proc_ctx.audit_ids_explicit {
        audit::AuditSubject::new_in_user_ns(
            proc_ctx.pid as u32,
            proc_ctx.audit_uid,
            proc_ctx.audit_gid,
            cap_raw,
            proc_ctx.user_ns_id,
        )
    } else if crate::user_namespace::user_ns_count() <= 1 {
        audit::AuditSubject::new(proc_ctx.pid as u32, proc_ctx.euid, proc_ctx.egid, cap_raw)
    } else {
        crate::process::try_audit_subject_for_pid(proc_ctx.pid)
            .unwrap_or_else(|| {
                audit::AuditSubject::unknown_creds(
                    proc_ctx.pid as u32,
                    audit::AuditSubject::ROOT_USER_NS_ID,
                )
            })
            .with_cap_id(cap_raw)
    };
    let timestamp = crate::time::get_ticks();
    let _ = audit::emit_capability_event(
        audit::AuditOutcome::Success,
        subject,
        cap_id.raw(),
        audit::AuditCapOperation::Allocate,
        None,
        0,
        timestamp,
    );
}

/// sys_socket - Create a UDP socket (syscall 41).
///
/// # Arguments
/// * `domain` - Address family (AF_INET = 2)
/// * `type_` - Socket type (SOCK_DGRAM = 2, may have SOCK_CLOEXEC/SOCK_NONBLOCK)
/// * `protocol` - Protocol (IPPROTO_UDP = 17, or 0 for default)
///
/// # Returns
/// File descriptor on success, negative errno on failure.
///
/// # Security
/// - Invokes LSM hook_net_socket for policy check
/// - Creates CapEntry with READ|WRITE|BIND rights (TCP also gets CONNECT|LISTEN|ACCEPT)
/// - Stores CapId in fd_table via SocketFile wrapper
pub(super) fn sys_socket(domain: i32, type_: i32, protocol: i32) -> SyscallResult {
    // Local domain sockets (AF_UNIX / AF_LOCAL)
    if domain as u32 == AF_UNIX {
        return sys_unix_socket(type_, protocol);
    }
    // Netlink kernel-userspace control sockets (AF_NETLINK / NETLINK_ROUTE)
    if domain as u32 == AF_NETLINK {
        return sys_netlink_socket(type_, protocol);
    }
    // Packet capture/injection sockets (AF_PACKET)
    if domain as u32 == AF_PACKET {
        return sys_packet_socket(type_, protocol);
    }
    // VirtIO-vsock guest/host/local stream sockets (AF_VSOCK = 40)
    if domain as u32 == super::vsock_sock::VSOCK_AF {
        return super::vsock_sock::sys_vsock_socket(type_, protocol);
    }
    // Raw IPv4 sockets (AF_INET + SOCK_RAW)
    if domain as u32 == AF_INET && ((type_ as u32) & !(SOCK_CLOEXEC | SOCK_NONBLOCK)) == 3 {
        return sys_inet_raw_socket(type_, protocol);
    }

    // Parse domain
    let domain_val =
        net::SocketDomain::from_raw(domain as u32).ok_or(SyscallError::EAFNOSUPPORT)?;

    // Parse type (handle SOCK_CLOEXEC/SOCK_NONBLOCK flags)
    let raw_ty = type_ as u32;
    let cloexec = raw_ty & SOCK_CLOEXEC != 0;
    let nonblock = raw_ty & SOCK_NONBLOCK != 0;
    let clean_ty = raw_ty & !(SOCK_CLOEXEC | SOCK_NONBLOCK);
    let ty = net::SocketType::from_raw(clean_ty).ok_or(SyscallError::EPROTOTYPE)?;

    // Parse protocol (infers default from socket type)
    let proto =
        net::SocketProtocol::from_raw(protocol as u32, ty).ok_or(SyscallError::EPROTONOSUPPORT)?;

    // Support AF_INET and AF_INET6
    if !matches!(
        domain_val,
        net::SocketDomain::Inet4 | net::SocketDomain::Inet6
    ) {
        return Err(SyscallError::EAFNOSUPPORT);
    }

    // Validate socket type and protocol combinations
    match (ty, proto) {
        (net::SocketType::Dgram, net::SocketProtocol::Udp) => {}
        (net::SocketType::Stream, net::SocketProtocol::Tcp) => {}
        _ => return Err(SyscallError::EPROTONOSUPPORT),
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process = get_process(pid).ok_or(SyscallError::ESRCH)?;

    // Prepare the exact SocketFile allocation, numeric fd,
    // files.max charge, CLOEXEC slot, capability backing, and capability LSM
    // permission before create_* publishes a socket in the global table.
    let (cap_authority, credentials) = {
        let proc = process.lock();
        (proc.capability_table_authority(), proc.shared_credentials())
    };
    let credential_authorization = credentials.begin_authorization();
    let ((prepared, socket), rights) = {
        let mut rights = cap::CapRights::READ | cap::CapRights::WRITE | cap::CapRights::BIND;
        if ty == net::SocketType::Stream && proto == net::SocketProtocol::Tcp {
            rights |= cap::CapRights::CONNECT | cap::CapRights::LISTEN | cap::CapRights::ACCEPT;
        }

        let pair = socket_publish_after_preflight(
            || {
                let descriptor =
                    crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)
                        .map_err(|_| SyscallError::ENOMEM)?;
                let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
                let (capability, net_ns_id, owner_host_uid) = {
                    let proc = process.lock();
                    let net_ns_id = proc.net_ns.id();
                    let owner_host_uid = {
                        let creds = credential_authorization.read();
                        proc.user_ns.map_uid_from_ns(creds.euid)
                    };
                    let capability = prepare_cap_allocation_authorized(
                        &proc,
                        &cap_authority,
                        credential_authorization,
                    )?;
                    (capability, net_ns_id, owner_host_uid)
                };
                Ok(PreparedSocketPublication {
                    descriptor,
                    fd_reservation,
                    capability,
                    net_ns_id,
                    owner_host_uid,
                })
            },
            |prepared| {
                // Derive the socket's persistent MAC subject from the
                // same owned credential authorization that mediated and reserved
                // its capability. The authorization remains live through socket,
                // capability, FD and audit publication, so a sibling credential
                // writer cannot splice two identities into one operation.
                let label = net::SocketLabel {
                    creator: *prepared.process_context(),
                    secmark: 0,
                };
                let sock = match (ty, proto) {
                    (net::SocketType::Dgram, net::SocketProtocol::Udp) => net::socket_table()
                        .create_udp_socket_in_domain(domain_val, label, prepared.net_ns_id())
                        .map_err(socket_error_to_syscall)?,
                    (net::SocketType::Stream, net::SocketProtocol::Tcp) => net::socket_table()
                        .create_tcp_socket_in_domain(domain_val, label, prepared.net_ns_id())
                        .map_err(socket_error_to_syscall)?,
                    _ => return Err(SyscallError::EPROTONOSUPPORT),
                };
                sock.set_owner_host_uid(prepared.owner_host_uid);
                Ok(sock)
            },
        )?;
        (pair, rights)
    };

    // U.S3-B: SOCK_CLOEXEC remains exclusively fd-side. The capability install
    // and reserved-fd commit below are both allocation-free and cannot return a
    // recoverable error after socket publication.
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::Socket(cap::Socket::new(socket.id, socket.net_ns_id.raw())),
        rights,
        cap::CapFlags::empty(),
    );
    let (fd, _cap_id) = prepared.commit(cap_entry, &socket, nonblock);

    Ok(fd as usize)
}

/// Prepare a socket-backed descriptor publication for accept/accept4 while no
/// accept-queue state is owned. All recoverable errors therefore leave the
/// pending child available to another or later accept attempt.
pub(super) fn prepare_accept_publication<'a>(
    process: crate::process::ProcessArc,
    cap_authority: &'a crate::process::CapabilityTableAuthority,
    cloexec: bool,
) -> Result<PreparedSocketPublication<'a>, SyscallError> {
    let descriptor = crate::process::FileDescriptor::try_prepare(mm::HeapClass::SocketObject)
        .map_err(|_| SyscallError::ENOMEM)?;
    let fd_reservation = FdPublicationReservation::try_new(process.clone(), cloexec)?;
    let (credentials, net_ns_id) = {
        let proc = process.lock();
        (proc.shared_credentials(), proc.net_ns.id())
    };
    let authorization = credentials.begin_authorization();
    let capability = {
        let proc = process.lock();
        prepare_cap_allocation_authorized(&proc, cap_authority, authorization)?
    };
    Ok(PreparedSocketPublication {
        descriptor,
        fd_reservation,
        capability,
        net_ns_id,
        owner_host_uid: None,
    })
}

/// sys_bind - Bind socket to local address (syscall 49).
///
/// # Arguments
/// * `fd` - Socket file descriptor
/// * `addr` - Pointer to sockaddr_in
/// * `addrlen` - Length of address structure
///
/// # Security
/// - Verifies CapRights::BIND
/// - Invokes LSM hook_net_bind for policy check
/// - Ports < 1024 require euid == 0 or NET_BIND_SERVICE capability
pub(super) fn sys_bind(fd: i32, addr: *const SockAddrIn, addrlen: u32) -> SyscallResult {
    if let Some((cap_id, unix_id, _nonblock)) = try_unix_handle_from_fd(fd)? {
        return sys_unix_bind(cap_id, unix_id, addr as *const u8, addrlen);
    }
    if let Some((cap_id, netlink_id, _nonblock)) = try_netlink_handle_from_fd(fd)? {
        return sys_netlink_bind(cap_id, netlink_id, addr as *const u8, addrlen);
    }
    if let Some((cap_id, packet_id, _nonblock)) = try_packet_handle_from_fd(fd)? {
        return sys_packet_bind(cap_id, packet_id, addr as *const u8, addrlen);
    }
    if let Some(vsock) = super::vsock_sock::try_vsock_from_fd(fd)? {
        return super::vsock_sock::sys_vsock_bind(&vsock, addr as *const u8, addrlen);
    }
    let (cap_id, socket_id, _nonblock) = socket_handle_from_fd(fd)?;
    let (entry, socket) = resolve_socket(cap_id, socket_id)?;

    // Check BIND right
    if !entry.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }

    // Get current process context for LSM check
    let ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;

    // P-7: Privileged port binding requires root-ns CAP_NET_BIND_SERVICE or
    // CapRights::NET_BIND_SERVICE (never bare euid == 0).
    let has_net_bind_cap = current_has_cap_rights(cap::CapRights::NET_BIND_SERVICE);
    let can_bind_privileged =
        crate::process::current_has_root_cap(crate::process::CAP_NET_BIND_SERVICE)
            || has_net_bind_cap;
    const PRIVILEGED_PORT_LIMIT: u16 = 1024;

    if socket.domain == net::SocketDomain::Inet6 {
        let user_addr6 = read_sockaddr_in6(addr as *const u8, addrlen)?;
        if user_addr6.sin6_family != AF_INET6 as u16 {
            return Err(SyscallError::EAFNOSUPPORT);
        }
        let port = user_addr6.port();
        if port != 0 && port < PRIVILEGED_PORT_LIMIT && !can_bind_privileged {
            return Err(SyscallError::EACCES);
        }
        let ip6 = net::Ipv6Addr(user_addr6.sin6_addr);
        let port_opt = Some(port);
        let map_bind_v6_err = |e: net::SocketError| match e {
            net::SocketError::InvalidState => SyscallError::EINVAL,
            other => socket_error_to_syscall(other),
        };
        if socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp {
            net::socket_table()
                .bind_udp_v6(&socket, &ctx, cap_id, ip6, port_opt, can_bind_privileged)
                .map_err(map_bind_v6_err)?;
        } else if socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp {
            super::uring_security::landlock_check_tcp(port, 1)?;
            net::socket_table()
                .bind_tcp_v6(&socket, &ctx, cap_id, ip6, port_opt, can_bind_privileged)
                .map_err(map_bind_v6_err)?;
        } else {
            return Err(SyscallError::EOPNOTSUPP);
        }
        return Ok(0);
    }

    // Read address from user space
    let user_addr = read_sockaddr_in(addr, addrlen)?;
    if user_addr.sin_family != AF_INET as u16 {
        return Err(SyscallError::EAFNOSUPPORT);
    }

    let port = user_addr.port();
    let ip = net::Ipv4Addr(user_addr.ip_bytes());

    // Early check for privileged port access
    if port != 0 && port < PRIVILEGED_PORT_LIMIT && !can_bind_privileged {
        return Err(SyscallError::EACCES);
    }
    if socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp {
        super::uring_security::landlock_check_tcp(port, 1)?;
    }

    // bind(0) requests port selection but retains the binding until close,
    // just like a caller-selected port. Only implicit auto-binds are ephemeral.
    let port_opt = Some(port);
    let policy = net::BindCharge::Explicit;
    if socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp {
        net::socket_table()
            .bind_udp(
                &socket,
                &ctx,
                cap_id,
                ip,
                port_opt,
                can_bind_privileged,
                policy,
            )
            .map_err(socket_error_to_syscall)?;
    } else if socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp {
        net::socket_table()
            .bind_tcp(
                &socket,
                &ctx,
                cap_id,
                ip,
                port_opt,
                can_bind_privileged,
                policy,
            )
            .map_err(socket_error_to_syscall)?;
    } else {
        return Err(SyscallError::EOPNOTSUPP);
    }

    Ok(0)
}

/// Process-scoped `bind(2)` for deferred non-SQPOLL `io_uring` link chains.
pub(super) fn sys_bind_for_process(
    process_arc: &ProcessArc,
    fd: i32,
    addr_ptr: usize,
    addrlen: u32,
    copy_addr: &mut dyn FnMut(usize, &mut [u8]) -> Result<(), SyscallError>,
) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    enum BindFdKind {
        Unix(cap::CapId, u64),
        Netlink(cap::CapId, u64),
        Packet(cap::CapId, u64),
        Vsock(super::vsock_sock::ResolvedVsockFd),
        Inet {
            cap_id: cap::CapId,
            socket_id: u64,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
            can_bind_privileged: bool,
        },
    }

    let kind = {
        let proc = process_arc.lock();
        let desc = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let any = desc.as_any();
        if let Some(uf) = any.downcast_ref::<UnixSocketFile>() {
            BindFdKind::Unix(uf.cap_id_val(), uf.unix_id)
        } else if let Some(nf) = any.downcast_ref::<NetlinkSocketFile>() {
            BindFdKind::Netlink(nf.cap_id_val(), nf.netlink_id)
        } else if let Some(pf) = any.downcast_ref::<PacketSocketFile>() {
            BindFdKind::Packet(pf.cap_id_val(), pf.packet_id)
        } else if let Some(vf) = any.downcast_ref::<super::vsock_sock::VsockSocketFile>() {
            BindFdKind::Vsock(super::vsock_sock::resolve_vsock_from_locked_proc(
                &proc, vf,
            )?)
        } else if let Some(sf) = any.downcast_ref::<SocketFile>() {
            let cap_id = sf.cap_id_val();
            let socket_id = sf.socket_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::Socket(ref h) if h.socket_id == socket_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
            let ctx = lsm_process_ctx_from_credentials(&proc, &creds);
            let root_cap =
                proc.user_ns.is_root() && creds.has_cap(crate::process::CAP_NET_BIND_SERVICE);
            drop(creds);
            let can_bind_privileged =
                root_cap || proc.has_cap_rights(cap::CapRights::NET_BIND_SERVICE);
            BindFdKind::Inet {
                cap_id,
                socket_id,
                entry,
                caller_ns_id: proc.net_ns.id(),
                ctx,
                can_bind_privileged,
            }
        } else {
            return Err(SyscallError::ENOTSOCK);
        }
    };

    match kind {
        BindFdKind::Unix(cap_id, unix_id) => super::unix_sock::sys_unix_bind_for_process(
            process_arc,
            cap_id,
            unix_id,
            addr_ptr,
            addrlen,
            copy_addr,
        ),
        BindFdKind::Netlink(cap_id, netlink_id) => {
            super::netlink_sock::sys_netlink_bind_for_process(
                process_arc,
                cap_id,
                netlink_id,
                addr_ptr,
                addrlen,
                copy_addr,
            )
        }
        BindFdKind::Packet(cap_id, packet_id) => super::packet_sock::sys_packet_bind_for_process(
            process_arc,
            cap_id,
            packet_id,
            addr_ptr,
            addrlen,
            copy_addr,
        ),
        BindFdKind::Vsock(resolved) => super::vsock_sock::sys_vsock_bind_for_process(
            process_arc,
            &resolved,
            addr_ptr,
            addrlen,
            copy_addr,
        ),
        BindFdKind::Inet {
            cap_id,
            socket_id,
            entry,
            caller_ns_id,
            ctx,
            can_bind_privileged,
        } => {
            let socket = net::socket_table()
                .get(socket_id)
                .ok_or(SyscallError::EBADF)?;
            if socket.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            if !entry.rights.allows(cap::CapRights::BIND) {
                return Err(SyscallError::EACCES);
            }
            const PRIVILEGED_PORT_LIMIT: u16 = 1024;
            if socket.domain == net::SocketDomain::Inet6 {
                if addr_ptr == 0 {
                    return Err(SyscallError::EFAULT);
                }
                if (addrlen as usize) < core::mem::size_of::<SockAddrIn6>() {
                    return Err(SyscallError::EINVAL);
                }
                let mut raw = [0u8; 28];
                copy_addr(addr_ptr, &mut raw)?;
                let mut sin6_addr = [0u8; 16];
                sin6_addr.copy_from_slice(&raw[8..24]);
                let user_addr6 = SockAddrIn6 {
                    sin6_family: u16::from_ne_bytes([raw[0], raw[1]]),
                    sin6_port: u16::from_ne_bytes([raw[2], raw[3]]),
                    sin6_flowinfo: u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]),
                    sin6_addr,
                    sin6_scope_id: u32::from_ne_bytes([raw[24], raw[25], raw[26], raw[27]]),
                };
                if user_addr6.sin6_family != AF_INET6 as u16 {
                    return Err(SyscallError::EAFNOSUPPORT);
                }
                let port = user_addr6.port();
                if port != 0 && port < PRIVILEGED_PORT_LIMIT && !can_bind_privileged {
                    return Err(SyscallError::EACCES);
                }
                let ip6 = net::Ipv6Addr(user_addr6.sin6_addr);
                let port_opt = Some(port);
                let map_bind_v6_err = |e: net::SocketError| match e {
                    net::SocketError::InvalidState => SyscallError::EINVAL,
                    other => socket_error_to_syscall(other),
                };
                if socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp {
                    net::socket_table()
                        .bind_udp_v6(&socket, &ctx, cap_id, ip6, port_opt, can_bind_privileged)
                        .map_err(map_bind_v6_err)?;
                } else if socket.ty == net::SocketType::Stream
                    && socket.proto == net::SocketProtocol::Tcp
                {
                    super::uring_security::landlock_check_tcp_for_process(process_arc, port, 1)?;
                    net::socket_table()
                        .bind_tcp_v6(&socket, &ctx, cap_id, ip6, port_opt, can_bind_privileged)
                        .map_err(map_bind_v6_err)?;
                } else {
                    return Err(SyscallError::EOPNOTSUPP);
                }
                return Ok(0);
            }

            if addr_ptr == 0 {
                return Err(SyscallError::EFAULT);
            }
            if (addrlen as usize) < core::mem::size_of::<SockAddrIn>() {
                return Err(SyscallError::EINVAL);
            }
            let mut raw = [0u8; 16];
            copy_addr(addr_ptr, &mut raw)?;
            let sin_family = u16::from_ne_bytes([raw[0], raw[1]]);
            if sin_family != AF_INET as u16 {
                return Err(SyscallError::EAFNOSUPPORT);
            }
            let port = u16::from_be_bytes([raw[2], raw[3]]);
            let ip = net::Ipv4Addr([raw[4], raw[5], raw[6], raw[7]]);
            if port != 0 && port < PRIVILEGED_PORT_LIMIT && !can_bind_privileged {
                return Err(SyscallError::EACCES);
            }
            if socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp {
                super::uring_security::landlock_check_tcp_for_process(process_arc, port, 1)?;
            }
            let port_opt = Some(port);
            let policy = net::BindCharge::Explicit;
            if socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp {
                net::socket_table()
                    .bind_udp(
                        &socket,
                        &ctx,
                        cap_id,
                        ip,
                        port_opt,
                        can_bind_privileged,
                        policy,
                    )
                    .map_err(socket_error_to_syscall)?;
            } else if socket.ty == net::SocketType::Stream
                && socket.proto == net::SocketProtocol::Tcp
            {
                net::socket_table()
                    .bind_tcp(
                        &socket,
                        &ctx,
                        cap_id,
                        ip,
                        port_opt,
                        can_bind_privileged,
                        policy,
                    )
                    .map_err(socket_error_to_syscall)?;
            } else {
                return Err(SyscallError::EOPNOTSUPP);
            }
            Ok(0)
        }
    }
}
///
/// Transitions a bound TCP socket to LISTEN state, enabling it to accept
/// incoming connections.
///
/// # Arguments
/// * `fd` - Socket file descriptor
/// * `backlog` - Maximum pending connections (clamped to system limits)
///
/// # Security
/// - Verifies CapRights::LISTEN (required for listen)
/// - Verifies CapRights::BIND if auto-bind is needed
/// - Invokes LSM hook_net_listen for policy check
/// - Auto-binds to ephemeral port if not already bound
enum ResolvedListenTarget {
    Unix {
        cap_id: cap::CapId,
        unix_id: u64,
        cached_sock: Option<Arc<crate::unix_socket::UnixSocketState>>,
        rights: cap::CapRights,
    },
    Inet {
        cap_id: cap::CapId,
        socket_id: u64,
        rights: cap::CapRights,
        has_net_bind_cap: bool,
    },
}

#[inline]
fn resolve_listen_fd_checked<F, H>(
    desc: &crate::process::FileDescriptor,
    backlog: i32,
    mut check_cap: F,
    mut has_net_bind: H,
) -> Result<ResolvedListenTarget, SyscallError>
where
    F: FnMut(
        cap::CapId,
        &dyn Fn(&cap::CapEntry) -> Result<cap::CapRights, SyscallError>,
    ) -> Result<cap::CapRights, SyscallError>,
    H: FnMut() -> bool,
{
    let any = desc.as_any();
    if let Some(usf) = any.downcast_ref::<UnixSocketFile>() {
        let cap_id = usf.cap_id_val();
        let unix_id = usf.unix_id;
        let rights = check_cap(cap_id, &|entry| match &entry.object {
            cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => Ok(entry.rights),
            _ => Err(SyscallError::ENOTSOCK),
        })?;
        return Ok(ResolvedListenTarget::Unix {
            cap_id,
            unix_id,
            cached_sock: usf.cached_sock_upgrade(),
            rights,
        });
    }
    if any.is::<NetlinkSocketFile>() || any.is::<PacketSocketFile>() {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if backlog < 0 {
        return Err(SyscallError::EINVAL);
    }
    if let Some(sf) = any.downcast_ref::<SocketFile>() {
        let cap_id = sf.cap_id_val();
        let socket_id = sf.socket_id;
        let rights = check_cap(cap_id, &|entry| match &entry.object {
            cap::CapObject::Socket(ref h) if h.socket_id == socket_id => Ok(entry.rights),
            _ => Err(SyscallError::ENOTSOCK),
        })?;
        return Ok(ResolvedListenTarget::Inet {
            cap_id,
            socket_id,
            rights,
            has_net_bind_cap: has_net_bind(),
        });
    }
    Err(SyscallError::ENOTSOCK)
}

#[inline]
fn execute_listen_target(
    target: ResolvedListenTarget,
    caller_ns_id: cap::NamespaceId,
    backlog: i32,
    ctx: &lsm::ProcessCtx,
    is_host_root: bool,
) -> SyscallResult {
    match target {
        ResolvedListenTarget::Unix {
            cap_id,
            unix_id,
            cached_sock,
            rights,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => crate::unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?,
            };
            if sock.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            if !rights.allows(cap::CapRights::LISTEN) {
                return Err(SyscallError::EACCES);
            }
            let effective_backlog = if backlog <= 0 { 1u32 } else { backlog as u32 };
            if !lsm::is_permissive_noop() {
                let lsm_ctx = sock.lsm_ctx(Some(cap_id));
                lsm::hook_net_listen(ctx, &lsm_ctx, effective_backlog)
                    .map_err(lsm_error_to_syscall)?;
            }
            crate::unix_socket::listen_unix(&sock, effective_backlog)?;
            Ok(0)
        }
        ResolvedListenTarget::Inet {
            cap_id,
            socket_id,
            rights,
            has_net_bind_cap,
        } => {
            let socket = net::socket_table()
                .get(socket_id)
                .ok_or(SyscallError::EBADF)?;
            if socket.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::EOPNOTSUPP);
            }
            if !rights.allows(cap::CapRights::LISTEN) {
                return Err(SyscallError::EACCES);
            }
            if socket.local_port().is_none() && !rights.allows(cap::CapRights::BIND) {
                return Err(SyscallError::EACCES);
            }
            let can_bind_privileged = is_host_root || has_net_bind_cap;
            if socket.domain == net::SocketDomain::Inet6 && socket.local_port().is_none() {
                net::socket_table()
                    .bind_tcp_v6(
                        &socket,
                        ctx,
                        cap_id,
                        net::Ipv6Addr::UNSPECIFIED,
                        None,
                        can_bind_privileged,
                    )
                    .map_err(socket_error_to_syscall)?;
            }
            net::socket_table()
                .listen(&socket, ctx, cap_id, backlog as u32, can_bind_privileged)
                .map_err(socket_error_to_syscall)?;
            Ok(0)
        }
    }
}

/// Tier-1 fast-leaf `listen(50)` using pre-verified `(files_ptr, cap_ptr, net_ns_id)`
/// and `FastLeafSlot` credentials (root user namespace only; single lock instead of 8).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_listen_fast_on_cpu(
    pid: ProcessId,
    tgid: ProcessId,
    uid_gid: u64,
    euid_egid: u64,
    has_root_net_bind_service: bool,
    files_ptr: usize,
    cap_ptr: usize,
    caller_ns_id: cap::NamespaceId,
    fd: i32,
    backlog: i32,
) -> Option<SyscallResult> {
    if files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let desc = match files.get_fd_direct(fd) {
                Some(d) => d,
                None => return Some(Err(SyscallError::EBADF)),
            };
            if desc.as_any().is::<super::vsock_sock::VsockSocketFile>() {
                return None;
            }
            Some(resolve_listen_fd_checked(
                &desc,
                backlog,
                |cap_id, check| {
                    cap_table
                        .with_entry(cap_id, check)
                        .map_err(cap_error_to_syscall)?
                },
                || cap_table.has_rights(cap::CapRights::NET_BIND_SERVICE),
            ))
        })
    }?;
    let target = match resolved {
        Ok(t) => t,
        Err(e) => return Some(Err(e)),
    };
    let euid = euid_egid as u32;
    let ctx = lsm::ProcessCtx::new(
        pid,
        tgid,
        uid_gid as u32,
        (uid_gid >> 32) as u32,
        euid,
        (euid_egid >> 32) as u32,
    );
    Some(execute_listen_target(
        target,
        caller_ns_id,
        backlog,
        &ctx,
        has_root_net_bind_service,
    ))
}

pub(super) fn sys_listen(fd: i32, backlog: i32) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let process_arc = get_process(pid).ok_or(SyscallError::ESRCH)?;
    sys_listen_for_process(&process_arc, fd, backlog)
}

/// Process-scoped `listen(2)` for deferred non-SQPOLL `io_uring` link chains.
pub(super) fn sys_listen_for_process(
    process_arc: &ProcessArc,
    fd: i32,
    backlog: i32,
) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    let (vsock_opt, listen_info) = {
        let proc = process_arc.lock();
        let desc = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        if let Some(vf) = desc
            .as_any()
            .downcast_ref::<super::vsock_sock::VsockSocketFile>()
        {
            (
                Some(super::vsock_sock::resolve_vsock_from_locked_proc(
                    &proc, vf,
                )?),
                None,
            )
        } else {
            let target = resolve_listen_fd_checked(
                &desc,
                backlog,
                |cap_id, check| {
                    let entry = proc
                        .capability_lookup(cap_id)
                        .map_err(cap_error_to_syscall)?;
                    check(&entry)
                },
                || proc.has_cap_rights(cap::CapRights::NET_BIND_SERVICE),
            )?;
            let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
            let has_root_net_bind_service =
                proc.user_ns.is_root() && creds.has_cap(crate::process::CAP_NET_BIND_SERVICE);
            let ctx = lsm_process_ctx_from_credentials(&proc, &creds);
            drop(creds);
            let caller_ns_id = proc.net_ns.id();
            (
                None,
                Some((target, caller_ns_id, ctx, has_root_net_bind_service)),
            )
        }
    };
    if let Some(vsock) = vsock_opt {
        return super::vsock_sock::sys_vsock_listen(&vsock, backlog);
    }
    let (target, caller_ns_id, ctx, has_root_net_bind_service) =
        listen_info.ok_or(SyscallError::ENOTSOCK)?;

    execute_listen_target(
        target,
        caller_ns_id,
        backlog,
        &ctx,
        has_root_net_bind_service,
    )
}

/// sys_accept - Accept a pending TCP connection (syscall 43, R51-1).
///
/// Extracts the first connection from the listen queue, creates a new
/// socket for it, and returns its file descriptor.
///
/// # Arguments
/// * `fd` - Listening socket file descriptor
/// * `addr` - Optional pointer to receive peer address
/// * `addrlen` - Optional pointer to address length
///
/// # Security
/// - Verifies CapRights::ACCEPT (required for accept)
/// - Invokes LSM hook_net_accept for policy check
/// - Returns EAGAIN for non-blocking if no connections pending
pub(super) fn sys_accept(fd: i32, addr: *mut SockAddrIn, addrlen: *mut u32) -> SyscallResult {
    sys_accept_common(fd, addr, addrlen, 0)
}

/// Linux accept4(2) (syscall 288): accept with atomic descriptor flags.
pub(super) fn sys_accept4(
    fd: i32,
    addr: *mut SockAddrIn,
    addrlen: *mut u32,
    flags: i32,
) -> SyscallResult {
    let flags = flags as u32;
    if flags & !(SOCK_CLOEXEC | SOCK_NONBLOCK) != 0 {
        return Err(SyscallError::EINVAL);
    }
    sys_accept_common_inner(fd, addr, addrlen, flags, false)
}

/// Non-blocking accept4 variant against a retained `FileDescriptor` and explicit
/// owning `ProcessArc` used by `io_uring` `IORING_ACCEPT_MULTISHOT`. Safe to run
/// from both the owning process and background `io-ctrl` / `SQPOLL` workers; returns
/// `(new_fd, new_cap_id)` directly from commit so teardown can verify exact file
/// identity before closing an unpublished fd.
pub(super) fn sys_accept4_file_nonblock_for_proc(
    target_proc: &ProcessArc,
    fd_obj: &FileDescriptor,
    fallback_cap: Option<&cap::CapEntry>,
    flags: i32,
) -> Result<(usize, cap::CapId), SyscallError> {
    let flags = flags as u32;
    if flags & !(SOCK_CLOEXEC | SOCK_NONBLOCK) != 0 {
        return Err(SyscallError::EINVAL);
    }
    match resolve_socket_fd_unified_inner(
        SocketFdSource::ByFile(fd_obj),
        fallback_cap,
        Some(target_proc),
        false,
    )? {
        SocketFdLookup::NotFound => Err(SyscallError::EBADF),
        SocketFdLookup::NotSocket => Err(SyscallError::ENOTSOCK),
        SocketFdLookup::Resolved(ResolvedSocketFd::Vsock(mut vsock)) => {
            vsock.nonblock = true;
            super::vsock_sock::sys_vsock_accept_for_proc(
                Some(target_proc),
                &vsock,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                flags,
            )
        }
        SocketFdLookup::Resolved(ResolvedSocketFd::Unix {
            cap_id,
            entry,
            sock,
            ..
        }) => sys_unix_accept_resolved_for_proc(
            Some(target_proc),
            cap_id,
            entry,
            sock,
            true,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            flags,
        ),
        SocketFdLookup::Resolved(ResolvedSocketFd::Inet {
            cap_id,
            entry,
            socket,
            ..
        }) => sys_tcp_accept_resolved_for_proc(
            Some(target_proc),
            cap_id,
            entry,
            socket,
            true,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            flags,
        ),
        SocketFdLookup::Resolved(ResolvedSocketFd::Netlink { .. })
        | SocketFdLookup::Resolved(ResolvedSocketFd::Packet { .. }) => {
            Err(SyscallError::EOPNOTSUPP)
        }
    }
}

pub(super) fn sys_accept_common(
    fd: i32,
    addr: *mut SockAddrIn,
    addrlen: *mut u32,
    accept_flags: u32,
) -> SyscallResult {
    sys_accept_common_inner(fd, addr, addrlen, accept_flags, false)
}

fn sys_accept_common_inner(
    fd: i32,
    addr: *mut SockAddrIn,
    addrlen: *mut u32,
    accept_flags: u32,
    force_nonblock: bool,
) -> SyscallResult {
    if let Some((cap_id, unix_id, listener_nonblock)) = try_unix_handle_from_fd(fd)? {
        return sys_unix_accept(
            cap_id,
            unix_id,
            listener_nonblock || force_nonblock,
            addr as *mut u8,
            addrlen,
            accept_flags,
        );
    }
    if let Some(mut vsock) = super::vsock_sock::try_vsock_from_fd(fd)? {
        if force_nonblock {
            vsock.nonblock = true;
        }
        return super::vsock_sock::sys_vsock_accept(&vsock, addr as *mut u8, addrlen, accept_flags);
    }
    if try_netlink_handle_from_fd(fd)?.is_some() || try_packet_handle_from_fd(fd)?.is_some() {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let (cap_id, socket_id, listener_nonblock) = socket_handle_from_fd(fd)?;
    let listener_nonblock = listener_nonblock || force_nonblock;
    let (entry, socket) = resolve_socket(cap_id, socket_id)?;
    sys_tcp_accept_resolved(
        cap_id,
        entry,
        socket,
        listener_nonblock,
        addr,
        addrlen,
        accept_flags,
    )
}

fn sys_tcp_accept_resolved(
    cap_id: cap::CapId,
    entry: cap::CapEntry,
    socket: net::SocketArc,
    listener_nonblock: bool,
    addr: *mut SockAddrIn,
    addrlen: *mut u32,
    accept_flags: u32,
) -> SyscallResult {
    sys_tcp_accept_resolved_for_proc(
        None,
        cap_id,
        entry,
        socket,
        listener_nonblock,
        addr,
        addrlen,
        accept_flags,
    )
    .map(|(fd, _)| fd)
}

#[allow(clippy::too_many_arguments)]
fn sys_tcp_accept_resolved_for_proc(
    target_proc: Option<&ProcessArc>,
    cap_id: cap::CapId,
    entry: cap::CapEntry,
    socket: net::SocketArc,
    listener_nonblock: bool,
    addr: *mut SockAddrIn,
    addrlen: *mut u32,
    accept_flags: u32,
) -> Result<(usize, cap::CapId), SyscallError> {
    // Only TCP sockets can accept
    if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
        return Err(SyscallError::EOPNOTSUPP);
    }

    // ACCEPT right required for accept()
    if !entry.rights.allows(cap::CapRights::ACCEPT) {
        return Err(SyscallError::EACCES);
    }

    // Must be in LISTEN state
    if !socket.is_listening() {
        return Err(SyscallError::EINVAL);
    }
    if !addr.is_null() && addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let process = match target_proc {
        Some(p) => Arc::clone(p),
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            get_process(pid).ok_or(SyscallError::ESRCH)?
        }
    };
    let cap_authority = { process.lock().capability_table_authority() };
    let cloexec = accept_flags & SOCK_CLOEXEC != 0;
    // Linux accept() does not inherit O_NONBLOCK from the listener; only
    // accept4(SOCK_NONBLOCK) marks the returned descriptor non-blocking.
    let child_nonblock = accept_flags & SOCK_NONBLOCK != 0;

    // Readiness is observed without consuming the child. Only
    // after every descriptor/capability resource is prepared do we atomically
    // recheck and pop. ENOMEM/EMFILE/LSM rejection therefore leaves the child
    // queued and retryable; a competing acceptor yields LostRace and retries.
    //
    // LostRace retries are bounded. Under sustained contention
    // (many threads accepting on one listener) an unbounded immediate-retry
    // loop monopolizes the CPU. After ACCEPT_LOST_RACE_YIELD_THRESHOLD
    // consecutive losses a non-blocking caller returns EAGAIN (a lost race
    // IS "no connection available for this caller" — POSIX-correct), and a
    // blocking caller yields the CPU before retrying, so competing acceptors
    // and the rest of the system always make progress.
    const ACCEPT_LOST_RACE_YIELD_THRESHOLD: u32 = 16;
    let mut lost_races: u32 = 0;
    let (prepared, child) = loop {
        // Snapshot `listen_waiters().wake_epoch()` BEFORE checking readiness so a
        // concurrent incoming connection or listener close between `NotReady` and
        // blocking cannot be lost across multiple accept() waiters (#449).
        let listen_waiters = socket.listen_waiters();
        let listen_epoch = listen_waiters.as_ref().map(|w| w.wake_epoch());
        let attempt = accept_after_preflight(
            socket.poll_readiness().readable,
            || prepare_accept_publication(process.clone(), &cap_authority, cloexec),
            || {
                net::socket_table()
                    .poll_accept_ready(&socket)
                    .map_err(socket_error_to_syscall)
            },
        )?;
        match attempt {
            AcceptPublicationAttempt::Ready { prepared, child } => break (prepared, child),
            AcceptPublicationAttempt::LostRace => {
                lost_races += 1;
                if lost_races >= ACCEPT_LOST_RACE_YIELD_THRESHOLD {
                    if listener_nonblock {
                        return Err(SyscallError::EAGAIN);
                    }
                    lost_races = 0;
                    if let Some(proc) = current_pid().and_then(get_process) {
                        proc.lock().enter_ready_at(crate::get_ticks());
                    }
                    yield_with_deferred_work();
                }
                continue;
            }
            AcceptPublicationAttempt::NotReady => {
                if listener_nonblock {
                    return Err(SyscallError::EAGAIN);
                }
                // Block on accept wait queue using the pre-check wake_epoch.
                if let (Some(waiters), Some(epoch)) = (listen_waiters, listen_epoch) {
                    match waiters.wait_since(epoch, None) {
                        net::WaitOutcome::Woken => continue,
                        net::WaitOutcome::Closed => return Err(SyscallError::ECONNABORTED),
                        net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
                        net::WaitOutcome::TimedOut => continue,
                        // Pending kill — interrupt the blocking accept.
                        net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                    }
                } else {
                    return Err(SyscallError::EINVAL);
                }
            }
        }
    };

    // Helper to clean up a child only for a post-dequeue policy rejection. All
    // resource failures happened before the dequeue and require no rollback.
    let cleanup_child = |c: &net::SocketArc| {
        c.mark_closed();
        net::socket_table().close(c.id);
    };

    // LSM accept hook (using child's context for peer info)
    let mut ctx = net::socket_table().ctx_from_socket(&child);
    ctx.cap = Some(cap_id);
    // use the Process-lock snapshot taken immediately before the
    // atomic pop, not a context captured before an arbitrarily long wait.
    if let Err(e) = lsm::hook_net_accept(prepared.process_context(), &ctx) {
        cleanup_child(&child);
        return Err(lsm_error_to_syscall(e));
    }

    // Pass network namespace ID to Socket capability (inherited from listener)
    // Child socket rights are limited to (READ|WRITE) & listener_rights.
    // This enforces capability monotonicity: a restricted listener cannot mint
    // broader child capabilities via accept().
    let child_rights = (cap::CapRights::READ | cap::CapRights::WRITE) & entry.rights;
    let cap_entry = cap::CapEntry::with_flags(
        cap::CapObject::Socket(cap::Socket::new(child.id, child.net_ns_id.raw())),
        child_rights,
        cap::CapFlags::empty(),
    );
    let (new_fd, new_cap) = prepared.commit(cap_entry, &child, child_nonblock);

    // peer-address copy failure is non-fatal after the child
    // descriptor is valid. Copy at most the caller-provided length and report
    // the actual sockaddr size; an invalid destination cannot kill the child.
    if !addr.is_null() {
        if child.domain == net::SocketDomain::Inet6 {
            if let (Some(rip6), Some(rport)) = (child.remote_ip6(), child.remote_port()) {
                let out = SockAddrIn6::from_addr(rip6, rport, 0);
                let _ = write_sockaddr_in6(&out, addr as *mut u8, addrlen);
            }
        } else if let (Some(rip), Some(rport)) = (child.remote_ip(), child.remote_port()) {
            let out = SockAddrIn::from_addr(rip, rport);
            let _ = write_sockaddr_in(&out, addr, addrlen);
        }
    }

    Ok((new_fd as usize, new_cap))
}

#[cfg(test)]
mod fd_open_transaction_tests {
    use super::*;
    use crate::process::{ConsoleFile, FileOps, Process};
    use core::sync::atomic::{AtomicUsize, Ordering};

    struct OpenProbe {
        length: Arc<AtomicUsize>,
        calls: Arc<AtomicUsize>,
        deny: bool,
    }

    impl FileOps for OpenProbe {
        fn clone_box(&self) -> Result<FileDescriptor, ()> {
            Err(())
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
            self
        }
        fn type_name(&self) -> &'static str {
            "OpenProbe"
        }
    }

    fn finish_probe(descriptor: &dyn FileOps) -> Result<(), SyscallError> {
        let probe = descriptor.as_any().downcast_ref::<OpenProbe>().unwrap();
        probe
            .calls
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
                count.checked_add(1)
            })
            .expect("bounded finalization probe counter");
        if probe.deny {
            return Err(SyscallError::EACCES);
        }
        probe.length.store(0, Ordering::SeqCst);
        Ok(())
    }

    fn prepare_probe(deny: bool) -> (PreparedVfsOpen, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        mm::publish_heap_budgets();
        let length = Arc::new(AtomicUsize::new(17));
        let calls = Arc::new(AtomicUsize::new(0));
        let descriptor = FileDescriptor::try_new(
            OpenProbe {
                length: length.clone(),
                calls: calls.clone(),
                deny,
            },
            mm::HeapClass::CoreProcess,
        )
        .unwrap();
        (
            PreparedVfsOpen::new(descriptor, finish_probe),
            length,
            calls,
        )
    }

    #[test]
    fn nofile_rejection_precedes_truncate_finalization() {
        let (prepared, length, calls) = prepare_probe(false);
        let mut process = Process::new(0x004013, 1, String::from("nofile-open-test"), 120);
        let mut nofile = process.effective_rlimit(crate::process::RLIMIT_NOFILE);
        nofile.rlim_cur = 0;
        process.set_rlimit(crate::process::RLIMIT_NOFILE, nofile);
        let result = prepared.finish_after(|_| process.reserve_fd().ok_or(SyscallError::EMFILE));
        assert!(matches!(result, Err(SyscallError::EMFILE)));
        assert_eq!(length.load(Ordering::SeqCst), 17);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(process.total_fd_charge_count(), 0);
    }

    #[test]
    fn publication_preflight_errors_never_truncate() {
        for error in [
            SyscallError::ENOMEM,
            SyscallError::EMFILE,
            SyscallError::EPERM,
            SyscallError::EAGAIN,
            SyscallError::EIO,
        ] {
            let (prepared, length, calls) = prepare_probe(false);
            assert!(
                matches!(prepared.finish_after(|_| Err::<(), _>(error)), Err(observed) if observed == error)
            );
            assert_eq!(length.load(Ordering::SeqCst), 17);
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert_eq!(Arc::strong_count(&length), 1);
        }
    }

    #[test]
    fn finalization_failure_returns_preflight_ownership() {
        let (prepared, length, calls) = prepare_probe(true);
        let resource = Arc::new(());
        let result = prepared.finish_after(|_| Ok(resource.clone()));
        assert!(matches!(result, Err(SyscallError::EACCES)));
        assert_eq!(Arc::strong_count(&resource), 1);
        assert_eq!(length.load(Ordering::SeqCst), 17);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn success_truncates_once_after_preflight() {
        let (prepared, length, calls) = prepare_probe(false);
        let (descriptor, publication) = prepared
            .finish_after(|_| {
                assert_eq!(length.load(Ordering::SeqCst), 17);
                assert_eq!(calls.load(Ordering::SeqCst), 0);
                Ok(42)
            })
            .unwrap();
        assert_eq!(publication, 42);
        assert_eq!(length.load(Ordering::SeqCst), 0);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        drop(descriptor);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn poll_follows_objects_not_standard_fd_numbers() {
        mm::publish_heap_budgets();
        let mut process = Process::new(0x004006, 1, String::from("poll-fd-test"), 120);
        for fd in 0..3 {
            assert!(matches!(poll_classify(&process, fd), FdKind::Nval));
        }
        let console =
            FileDescriptor::try_new(ConsoleFile { readable: true }, mm::HeapClass::CoreProcess)
                .unwrap();
        assert!(process.replace_fd_charged(9, console).unwrap().is_none());
        assert!(matches!(poll_classify(&process, 9), FdKind::Stdin));
        let output =
            FileDescriptor::try_new(ConsoleFile { readable: false }, mm::HeapClass::CoreProcess)
                .unwrap();
        assert!(process.replace_fd_charged(0, output).unwrap().is_none());
        assert!(matches!(poll_classify(&process, 0), FdKind::ConsoleOut));
        let (ordinary, _, _) = prepare_probe(false);
        drop(process.replace_fd_charged(0, ordinary.descriptor).unwrap());
        assert!(matches!(poll_classify(&process, 0), FdKind::AlwaysReady));
        drop(process.remove_fd(0).unwrap());
        drop(process.remove_fd(9).unwrap());
        assert!(matches!(poll_classify(&process, 0), FdKind::Nval));
        assert_eq!(process.total_fd_charge_count(), 0);
    }
}

#[cfg(test)]
mod socket_publication_tests {
    use super::*;
    use alloc::collections::VecDeque;
    use core::cell::Cell;

    struct DropMarker<'a>(&'a Cell<usize>);

    impl Drop for DropMarker<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn socket_resource_failure_precedes_all_publication() {
        // Deterministic ENOMEM/EMFILE injection at the exact
        // preflight boundary. The socket-publication closure is a tripwire;
        // capability publication is independently covered by cap's prepared-
        // allocation visibility/rollback tests.
        for error in [SyscallError::ENOMEM, SyscallError::EMFILE] {
            let socket_publications = Cell::new(0usize);
            let result = socket_publish_after_preflight(
                || Err::<(), _>(error),
                |_| {
                    socket_publications.set(socket_publications.get() + 1);
                    Ok(())
                },
            );
            assert_eq!(result, Err(error));
            assert_eq!(
                socket_publications.get(),
                0,
                "resource rejection must precede socket-table publication"
            );
        }
    }

    #[test]
    fn socket_publish_failure_drops_every_prepared_resource() {
        let drops = Cell::new(0usize);
        let result = socket_publish_after_preflight(
            || Ok::<_, SyscallError>(DropMarker(&drops)),
            |_| Err::<(), _>(SyscallError::ENOMEM),
        );
        assert!(matches!(result, Err(SyscallError::ENOMEM)));
        assert_eq!(drops.get(), 1, "failed create must roll preflight back");
    }

    #[test]
    fn accept_failure_keeps_child_queued_and_retryable() {
        for error in [SyscallError::ENOMEM, SyscallError::EMFILE] {
            let child = 0x1803_7000_u64;
            let mut queue = VecDeque::from([child]);
            let pop_calls = Cell::new(0usize);
            let ready = !queue.is_empty();
            let failed = accept_after_preflight(
                ready,
                || Err::<(), _>(error),
                || {
                    pop_calls.set(pop_calls.get() + 1);
                    Ok(queue.pop_front())
                },
            );
            assert!(matches!(failed, Err(e) if e == error));
            assert_eq!(pop_calls.get(), 0, "failed preflight must not dequeue");
            assert_eq!(queue.front(), Some(&child));

            let retry = accept_after_preflight(
                !queue.is_empty(),
                || Ok::<_, SyscallError>(()),
                || Ok(queue.pop_front()),
            )
            .expect("retry preflight");
            match retry {
                AcceptPublicationAttempt::Ready {
                    prepared: (),
                    child: accepted,
                } => assert_eq!(accepted, child),
                _ => panic!("queued child was not retryable after resource failure"),
            }
            assert!(queue.is_empty());
        }
    }

    #[test]
    fn accept_lost_race_releases_preflight_before_retry() {
        let drops = Cell::new(0usize);
        let attempt = accept_after_preflight(
            true,
            || Ok::<_, SyscallError>(DropMarker(&drops)),
            || Ok::<Option<u64>, _>(None),
        )
        .expect("lost-race attempt");
        assert!(matches!(attempt, AcceptPublicationAttempt::LostRace));
        assert_eq!(drops.get(), 1);
    }
}

/// sys_connect - Connect a TCP socket (syscall 42).
///
/// Initiates a TCP three-way handshake for stream sockets.
///
/// # Arguments
/// * `fd` - Socket file descriptor
/// * `addr` - Pointer to sockaddr_in with destination address
/// * `addrlen` - Length of address structure
///
/// # Security
/// - Verifies CapRights::CONNECT for initiating connect()
/// - Verifies CapRights::WRITE for sending SYN
/// - Verifies CapRights::BIND if socket not yet bound (auto-bind)
/// - Invokes LSM hook_net_send for policy check
///
/// # Returns
/// - 0 on success (connection established or in progress)
/// - EINPROGRESS for non-blocking sockets when handshake is in progress
/// - EISCONN if already connected
pub(super) fn sys_connect(fd: i32, addr: *const SockAddrIn, addrlen: u32) -> SyscallResult {
    if let Some((cap_id, unix_id, _nonblock)) = try_unix_handle_from_fd(fd)? {
        return sys_unix_connect(cap_id, unix_id, addr as *const u8, addrlen);
    }
    if let Some((cap_id, netlink_id, _nonblock)) = try_netlink_handle_from_fd(fd)? {
        return sys_netlink_connect(cap_id, netlink_id, addr as *const u8, addrlen);
    }
    if let Some(vsock) = super::vsock_sock::try_vsock_from_fd(fd)? {
        return super::vsock_sock::sys_vsock_connect(&vsock, addr as *const u8, addrlen);
    }
    if try_packet_handle_from_fd(fd)?.is_some() {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let (cap_id, socket_id, nonblock) = socket_handle_from_fd(fd)?;
    let (entry, socket) = resolve_socket(cap_id, socket_id)?;
    sys_connect_inet_resolved(cap_id, &entry, &socket, nonblock, addr, addrlen)
}

/// Linux routes IPv4 `connect`/`sendto`/`sendmsg` targeting `0.0.0.0`
/// (`INADDR_ANY`) to loopback (`127.0.0.1`).
#[inline]
fn normalize_v4_dst_ip(ip: net::Ipv4Addr) -> net::Ipv4Addr {
    if ip.is_unspecified() {
        net::Ipv4Addr::new(127, 0, 0, 1)
    } else {
        ip
    }
}

fn sys_connect_inet_resolved(
    cap_id: cap::CapId,
    entry: &cap::CapEntry,
    socket: &net::SocketArc,
    nonblock: bool,
    addr: *const SockAddrIn,
    addrlen: u32,
) -> SyscallResult {
    let is_tcp = socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp;
    let is_udp = socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp;
    // Allow AF_INET and AF_INET6 UDP connect() in addition to TCP connect().
    if !is_tcp && !is_udp {
        return Err(SyscallError::EOPNOTSUPP);
    }

    // CONNECT right required for TCP connect(); UDP sockets don't mint CONNECT right.
    if is_tcp && !entry.rights.allows(cap::CapRights::CONNECT) {
        return Err(SyscallError::EACCES);
    }

    // WRITE right required to transmit SYN or connect UDP peer
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }

    // BIND right required if auto-bind is needed
    if socket.local_port().is_none() && !entry.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }

    // Current process context for LSM
    let ctx = lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?;

    let (dst_ip, dst_port) = if socket.domain == net::SocketDomain::Inet6 {
        let dest6 = read_sockaddr_in6(addr as *const u8, addrlen)?;
        if dest6.sin6_family != AF_INET6 as u16 {
            return Err(SyscallError::EAFNOSUPPORT);
        }
        let dst_port = dest6.port();
        if dst_port == 0 {
            return Err(SyscallError::EINVAL);
        }
        let dst_ip6 = net::Ipv6Addr(dest6.sin6_addr);
        if is_udp {
            if let Some(_v4) = dst_ip6.to_ipv4_mapped() {
                if socket.ipv6_v6only() {
                    return Err(SyscallError::ENETUNREACH);
                }
            }
            if dest6.sin6_scope_id != 0 {
                let _ = resolve_ifindex_primary_ip_in_ns(socket.net_ns_id.0, dest6.sin6_scope_id)?;
            }
            net::socket_table()
                .connect_udp_v6_scoped(
                    &socket,
                    &ctx,
                    cap_id,
                    dst_ip6,
                    dst_port,
                    dest6.sin6_scope_id,
                )
                .map_err(socket_error_to_syscall)?;
            return Ok(0);
        }
        if let Some(v4) = dst_ip6.to_ipv4_mapped() {
            if socket.ipv6_v6only() {
                return Err(SyscallError::ENETUNREACH);
            }
            (normalize_v4_dst_ip(v4), dst_port)
        } else {
            // Native IPv6 TCP connect (loopback ::1 or local link-local).
            super::uring_security::landlock_check_tcp(dst_port, 2)?;
            match net::socket_table()
                .tcp_v6_connect_loopback(&socket, &ctx, cap_id, dst_ip6, dst_port)
            {
                Ok(()) => return Ok(0),
                Err(e) => {
                    if !dst_ip6.is_loopback()
                        && !matches!(
                            e,
                            net::SocketError::ConnectionRefused
                                | net::SocketError::ConnectionReset
                                | net::SocketError::ConnectionTimedOut
                        )
                    {
                        return Err(SyscallError::ENETUNREACH);
                    }
                    return Err(socket_error_to_syscall(e));
                }
            }
        }
    } else {
        // Read destination address
        let dest = read_sockaddr_in(addr, addrlen)?;
        if dest.sin_family != AF_INET as u16 {
            return Err(SyscallError::EAFNOSUPPORT);
        }
        let dst_port = dest.port();
        if dst_port == 0 {
            return Err(SyscallError::EINVAL);
        }
        (
            normalize_v4_dst_ip(net::Ipv4Addr(dest.ip_bytes())),
            dst_port,
        )
    };
    if is_udp {
        net::socket_table()
            .connect_udp_v4(socket, &ctx, cap_id, dst_ip, dst_port)
            .map_err(socket_error_to_syscall)?;
        return Ok(0);
    }
    super::uring_security::landlock_check_tcp(dst_port, 2)?;

    // Source IP: resolve consistently with the IPv4 TX path (loopback -> 127.0.0.1,
    // external -> namespace our_ip) when unbound or bound to INADDR_ANY.
    if is_tcp && socket.tcp_fastopen_connect() {
        // Linux TCP_FASTOPEN_CONNECT: authorize `hook_net_connect` under this
        // connecting process and atomically claim the deferred destination under
        // the socket operation lock when a TFO cookie is cached.
        let src_ip = net::select_source_ip(socket.local_ip(), dst_ip, socket.net_ns_id.0);
        if net::socket_table()
            .try_defer_fastopen_connect(socket, &ctx, cap_id, src_ip, dst_ip, dst_port)
            .map_err(socket_error_to_syscall)?
        {
            return Ok(0);
        }
    }
    complete_tcp_v4_connect(
        socket,
        &ctx,
        cap_id,
        dst_ip,
        dst_port,
        nonblock,
        &[],
        socket.tcp_fastopen_connect(),
    )
    .map(|_| 0)
}

/// Complete a TCPv4 active open (optionally embedding `initial_data` inside the
/// TFO SYN on a cached cookie hit). Returns the number of `initial_data` bytes
/// already embedded in the SYN segment (`0` on ordinary connect or cache miss).
#[allow(clippy::too_many_arguments)]
fn complete_tcp_v4_connect(
    socket: &net::SocketArc,
    ctx: &lsm::ProcessCtx,
    cap_id: cap::CapId,
    dst_ip: net::Ipv4Addr,
    dst_port: u16,
    nonblock: bool,
    initial_data: &[u8],
    use_fastopen: bool,
) -> SyscallResult {
    let src_ip = net::select_source_ip(socket.local_ip(), dst_ip, socket.net_ns_id.0);

    // Phase 1: Build SYN (or TFO SYN+data) segment and install TCB (non-blocking)
    let (syn_result, tfo_sent) = net::socket_table()
        .connect_with_fastopen_opts(
            socket,
            ctx,
            cap_id,
            src_ip,
            dst_ip,
            dst_port,
            initial_data,
            use_fastopen,
        )
        .map_err(socket_error_to_syscall)?;

    finish_tcp_v4_connect_tx_and_wait(socket, nonblock, syn_result, tfo_sent)
}

/// Transmit an already-built active-open SYN (or TFO SYN+DATA) and wait for
/// handshake completion. Plain-SYN fallback retransmission on a TFO SYN+DATA
/// timeout is driven from the TCP timer on the same 4-tuple and ISN (RFC 7413 §4.2.2)
/// so buffered early data is never duplicated and nonblocking sockets also recover.
fn finish_tcp_v4_connect_tx_and_wait(
    socket: &net::SocketArc,
    nonblock: bool,
    syn_result: net::TcpConnectResult,
    tfo_sent: usize,
) -> SyscallResult {
    // Blocking connect uses a reasonable timeout to avoid indefinite blocks
    const TCP_CONNECT_TIMEOUT_NS: u64 = 60_000_000_000; // 60 seconds (Linux tcp_syn_retries ~63s)

    // REVIEW FIX: the generic transmit path reserves and publishes
    // conntrack together with device queue acceptance. Pre-seeding here would
    // leave a ghost SYN on QueueFull and double-account successful sends.

    // Capture the exact TCB wait-queue identity and attempt generation returned
    // atomically during connection initiation so a concurrent abort + reconnect
    // can never be confused with this attempt.
    let attempt_waiters = syn_result.state_waiters.clone();
    let attempt_gen = syn_result.attempt_gen;

    // Phase 2: Transmit the SYN segment via network device (or loopback `lo`)
    // Abort only our matching connect attempt if TX fails.
    if let Err(e) = net::transmit_tcp_connect_opts(syn_result, socket.net_ns_id.0, socket.ip_ttl())
    {
        let _ = net::socket_table().abort_tcp_connect_if_matching(socket, &attempt_waiters);
        return Err(tx_error_to_syscall(e));
    }

    // RFC 7413: for nonblocking calls where TFO SYN+data succeeded on a cookie
    // cache hit, the initial bytes are already in flight inside the SYN so return
    // `Ok(tfo_sent)` immediately instead of `EINPROGRESS`. Blocking calls still
    // wait for handshake completion below so connection refusal/timeout propagates.
    if tfo_sent > 0 && nonblock {
        return Ok(tfo_sent);
    }

    // Non-blocking connect without TFO SYN data: if loopback already completed
    // the 3-way handshake synchronously, POSIX permits returning 0 immediately;
    // otherwise return EINPROGRESS.
    if nonblock {
        let established = socket
            .tcp_state_for_waiters(&attempt_waiters)
            .is_some_and(is_tcp_connect_established);
        if established {
            return Ok(tfo_sent);
        }
        return Err(SyscallError::EINPROGRESS);
    }

    // Phase 3: Blocking connect - sleep on the socket's TCP state wait queue
    // until handshake completion (`Established`/`CloseWait`/etc.), RST/abort
    // (`Closed`/`None`), signal (`EINTR`), or timeout (`ETIMEDOUT`). Never spin
    // or `hlt` in `Running`.
    wait_tcp_connect_complete_for_attempt(
        net::socket_table(),
        socket,
        attempt_waiters,
        attempt_gen,
        tfo_sent,
        TCP_CONNECT_TIMEOUT_NS,
        |waiters, epoch, remaining_ns| waiters.wait_since(epoch, Some(remaining_ns)),
    )
}

#[inline]
fn is_tcp_connect_established(state: net::TcpState) -> bool {
    matches!(
        state,
        net::TcpState::Established
            | net::TcpState::CloseWait
            | net::TcpState::FinWait1
            | net::TcpState::FinWait2
            | net::TcpState::Closing
            | net::TcpState::LastAck
            | net::TcpState::TimeWait
    )
}

#[inline]
fn classify_tcp_connect_failure_for_attempt(
    socket: &net::SocketArc,
    attempt_waiters: &net::WaitQueueArc,
    attempt_gen: u32,
) -> SyscallError {
    let pe = match socket.take_pending_error_for_attempt(attempt_gen) {
        Some(errno) if errno != 0 => {
            let _ = attempt_waiters.take_terminal_error();
            errno
        }
        _ => {
            // Fall back to this attempt's own WaitQueue terminal errno whenever
            // `opt_pending_error` was already consumed (e.g. concurrent
            // `getsockopt(SO_ERROR)`) or overwritten by a newer reconnect.
            attempt_waiters.take_terminal_error()
        }
    };
    match pe {
        110 => SyscallError::ETIMEDOUT,
        104 => SyscallError::ECONNRESET,
        101 => SyscallError::ENETUNREACH,
        113 => SyscallError::EHOSTUNREACH,
        _ => SyscallError::ECONNREFUSED,
    }
}

#[cfg(test)]
fn wait_tcp_connect_complete<F>(
    table: &net::SocketTable,
    socket: &net::SocketArc,
    tfo_sent: usize,
    timeout_ns: u64,
    wait_fn: F,
) -> SyscallResult
where
    F: FnMut(&net::WaitQueueArc, u64, u64) -> net::WaitOutcome,
{
    let attempt_gen = socket.connect_attempt_gen();
    let Some(attempt_waiters) = socket.tcp_waiters() else {
        return match socket
            .take_pending_error_for_attempt(attempt_gen)
            .unwrap_or(0)
        {
            110 => Err(SyscallError::ETIMEDOUT),
            104 => Err(SyscallError::ECONNRESET),
            101 => Err(SyscallError::ENETUNREACH),
            113 => Err(SyscallError::EHOSTUNREACH),
            _ => Err(SyscallError::ECONNREFUSED),
        };
    };
    wait_tcp_connect_complete_for_attempt(
        table,
        socket,
        attempt_waiters,
        attempt_gen,
        tfo_sent,
        timeout_ns,
        wait_fn,
    )
}

fn wait_tcp_connect_complete_for_attempt<F>(
    table: &net::SocketTable,
    socket: &net::SocketArc,
    attempt_waiters: net::WaitQueueArc,
    attempt_gen: u32,
    tfo_sent: usize,
    timeout_ns: u64,
    mut wait_fn: F,
) -> SyscallResult
where
    F: FnMut(&net::WaitQueueArc, u64, u64) -> net::WaitOutcome,
{
    let start_ns = crate::time::monotonic_ns();
    let deadline_ns = start_ns.saturating_add(timeout_ns);

    loop {
        // Snapshot the wait queue's wake epoch strictly BEFORE inspecting
        // `tcp_state_for_waiters()` so a concurrent SYN-ACK / RST / abort
        // transition cannot wake between the state check and sleeping.
        let epoch = attempt_waiters.wake_epoch();

        match socket.tcp_state_for_waiters(&attempt_waiters) {
            Some(state) if is_tcp_connect_established(state) => return Ok(tfo_sent),
            Some(net::TcpState::Closed) => {
                return match table.abort_tcp_connect_if_matching(socket, &attempt_waiters) {
                    net::ConnectAbortOutcome::AlreadyEstablished => Ok(tfo_sent),
                    net::ConnectAbortOutcome::Replaced
                    | net::ConnectAbortOutcome::Aborted
                    | net::ConnectAbortOutcome::AlreadyClosed => {
                        Err(classify_tcp_connect_failure_for_attempt(
                            socket,
                            &attempt_waiters,
                            attempt_gen,
                        ))
                    }
                };
            }
            None => {
                // Either our TCB was already cleaned up (`None`) or another
                // thread installed a replacement connect attempt. Attempt-bound
                // consumption never touches a replacement's pending error.
                return Err(classify_tcp_connect_failure_for_attempt(
                    socket,
                    &attempt_waiters,
                    attempt_gen,
                ));
            }
            _ => {} // Still connecting (`SynSent` / `SynReceived`)
        }

        let now_ns = crate::time::monotonic_ns();
        let remaining_ns = deadline_ns.saturating_sub(now_ns);
        if remaining_ns == 0 {
            return match table.abort_tcp_connect_if_matching(socket, &attempt_waiters) {
                net::ConnectAbortOutcome::AlreadyEstablished => Ok(tfo_sent),
                net::ConnectAbortOutcome::Aborted => Err(SyscallError::ETIMEDOUT),
                net::ConnectAbortOutcome::AlreadyClosed | net::ConnectAbortOutcome::Replaced => {
                    Err(classify_tcp_connect_failure_for_attempt(
                        socket,
                        &attempt_waiters,
                        attempt_gen,
                    ))
                }
            };
        }

        if let Some(pid) = current_pid() {
            if super::should_interrupt_blocking_wait(pid) {
                return match table.abort_tcp_connect_if_matching(socket, &attempt_waiters) {
                    net::ConnectAbortOutcome::AlreadyEstablished => Ok(tfo_sent),
                    net::ConnectAbortOutcome::Aborted => Err(SyscallError::EINTR),
                    net::ConnectAbortOutcome::AlreadyClosed
                    | net::ConnectAbortOutcome::Replaced => {
                        Err(classify_tcp_connect_failure_for_attempt(
                            socket,
                            &attempt_waiters,
                            attempt_gen,
                        ))
                    }
                };
            }
        }

        match wait_fn(&attempt_waiters, epoch, remaining_ns) {
            net::WaitOutcome::Woken => {}
            net::WaitOutcome::TimedOut => {
                return match table.abort_tcp_connect_if_matching(socket, &attempt_waiters) {
                    net::ConnectAbortOutcome::AlreadyEstablished => Ok(tfo_sent),
                    net::ConnectAbortOutcome::Aborted => Err(SyscallError::ETIMEDOUT),
                    net::ConnectAbortOutcome::AlreadyClosed
                    | net::ConnectAbortOutcome::Replaced => {
                        Err(classify_tcp_connect_failure_for_attempt(
                            socket,
                            &attempt_waiters,
                            attempt_gen,
                        ))
                    }
                };
            }
            net::WaitOutcome::Interrupted => {
                return match table.abort_tcp_connect_if_matching(socket, &attempt_waiters) {
                    net::ConnectAbortOutcome::AlreadyEstablished => Ok(tfo_sent),
                    net::ConnectAbortOutcome::Aborted => Err(SyscallError::EINTR),
                    net::ConnectAbortOutcome::AlreadyClosed
                    | net::ConnectAbortOutcome::Replaced => {
                        Err(classify_tcp_connect_failure_for_attempt(
                            socket,
                            &attempt_waiters,
                            attempt_gen,
                        ))
                    }
                };
            }
            net::WaitOutcome::Closed => {
                return match table.abort_tcp_connect_if_matching(socket, &attempt_waiters) {
                    net::ConnectAbortOutcome::AlreadyEstablished => Ok(tfo_sent),
                    net::ConnectAbortOutcome::Replaced
                    | net::ConnectAbortOutcome::Aborted
                    | net::ConnectAbortOutcome::AlreadyClosed => {
                        Err(classify_tcp_connect_failure_for_attempt(
                            socket,
                            &attempt_waiters,
                            attempt_gen,
                        ))
                    }
                };
            }
            net::WaitOutcome::NoProcess => {
                return match table.abort_tcp_connect_if_matching(socket, &attempt_waiters) {
                    net::ConnectAbortOutcome::AlreadyEstablished => Ok(tfo_sent),
                    net::ConnectAbortOutcome::Aborted => Err(SyscallError::ESRCH),
                    net::ConnectAbortOutcome::AlreadyClosed
                    | net::ConnectAbortOutcome::Replaced => {
                        Err(classify_tcp_connect_failure_for_attempt(
                            socket,
                            &attempt_waiters,
                            attempt_gen,
                        ))
                    }
                };
            }
        }
    }
}

/// sys_sendto - Send UDP datagram (syscall 44).
///
/// # Arguments
/// * `fd` - Socket file descriptor
/// * `buf` - Data buffer
/// * `len` - Data length
/// * `flags` - Send flags (MSG_DONTWAIT supported)
/// * `dest_addr` - Destination address
/// * `addrlen` - Length of destination address
///
/// # Security
/// - Verifies CapRights::WRITE
/// - Invokes LSM hook_net_send for policy check
/// - Auto-binds to ephemeral port if not bound
/// Single-lock unified socket FD resolution for `read`/`write`/`sendto`/`recvfrom`.
///
/// Extracts the socket handle, verifies its capability entry, reads the caller's
/// network namespace ID, and snapshots the LSM `ProcessCtx` (plus `UnixPeerCred`
/// for `AF_UNIX`) under ONE `Process` lock reusing `entry_proc` — eliminating
/// 4 redundant `PROCESS_TABLE.read()` + `Process::lock()` cycles per socket I/O.
pub(super) enum ResolvedSocketFd {
    Inet {
        cap_id: cap::CapId,
        entry: cap::CapEntry,
        socket: net::SocketArc,
        nonblock: bool,
        ctx: lsm::ProcessCtx,
    },
    Unix {
        cap_id: cap::CapId,
        entry: cap::CapEntry,
        sock: Arc<crate::unix_socket::UnixSocketState>,
        nonblock: bool,
        ctx: lsm::ProcessCtx,
        cred: crate::unix_socket::UnixPeerCred,
    },
    Netlink {
        cap_id: cap::CapId,
        entry: cap::CapEntry,
        sock: Arc<crate::netlink::NetlinkSocketState>,
        nonblock: bool,
        ctx: lsm::ProcessCtx,
    },
    Packet {
        cap_id: cap::CapId,
        entry: cap::CapEntry,
        sock: Arc<crate::packet_sock::PacketSocketState>,
        nonblock: bool,
        ctx: lsm::ProcessCtx,
    },
    Vsock(super::vsock_sock::ResolvedVsockFd),
}

impl ResolvedSocketFd {
    #[inline]
    pub(super) fn is_nonblocking(&self) -> bool {
        match self {
            ResolvedSocketFd::Inet { nonblock, .. }
            | ResolvedSocketFd::Unix { nonblock, .. }
            | ResolvedSocketFd::Netlink { nonblock, .. }
            | ResolvedSocketFd::Packet { nonblock, .. } => *nonblock,
            ResolvedSocketFd::Vsock(vsock) => vsock.nonblock,
        }
    }
}

pub(super) enum SocketFdLookup {
    NotFound,
    NotSocket,
    Resolved(ResolvedSocketFd),
}

/// Compact 40-byte fast-path lookup for non-socket `sys_read`/`sys_write` FDs
/// (pipes, regular files, eventfd, timerfd, signalfd), avoiding allocating and
/// moving the large `ResolvedSocketFd` enum on the kernel stack.
pub(super) enum FastRwLookup {
    Direct(crate::poll::OwnedDirectRw),
    EventFd {
        id: u64,
        rights: cap::CapRights,
        cached: Option<Arc<crate::event_fd::EventFdInstance>>,
    },
    TimerFd {
        id: u64,
        rights: cap::CapRights,
        cached: Option<Arc<crate::event_fd::TimerFdInstance>>,
    },
    SignalFd {
        id: u64,
        rights: cap::CapRights,
        cached: Option<Arc<crate::event_fd::SignalFdInstance>>,
    },
}

/// Fast single-lock classifier for `count > 0 && count <= MAX_RW_SIZE`.
/// Returns `Ok(Some(..))` for pipes, regular files, and event/timer/signal FDs;
/// returns `Ok(None)` for console, sockets, pidfd, or fallback FDs.
#[inline]
/// Single-lock FD classifier for `sys_read`/`sys_write` that keeps the fast
/// path (`Direct`, `EventFd`, `TimerFd`, `SignalFd`) on a compact 40-byte
/// `FastRwLookup` return value without ever taking the PCB/FD lock twice on
/// sockets, consoles, or other descriptors.
///
/// - When `Ok(Some(fast))` is returned, `slow_out` is left uninitialized.
/// - When `Ok(None)` is returned, `slow_out` has been initialized with the
///   resolved `RwFdLookup` under the same single `Process` lock.
pub(super) fn classify_rw_fd_fast_or_slow(
    fd: i32,
    count: usize,
    fast_max_count: usize,
    entry_proc: Option<&ProcessArc>,
    need_unix_cred: bool,
    slow_out: &mut core::mem::MaybeUninit<RwFdLookup>,
) -> Result<Option<FastRwLookup>, SyscallError> {
    enum RawRwKind {
        Inet {
            cap_id: cap::CapId,
            socket_id: u64,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
        },
        Unix {
            cap_id: cap::CapId,
            unix_id: u64,
            cached_sock: Option<Arc<crate::unix_socket::UnixSocketState>>,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
            cred: crate::unix_socket::UnixPeerCred,
            eff_ids: crate::process::EffectiveHostIdSnapshot,
            non_root_user_ns: Option<Arc<crate::user_namespace::UserNamespace>>,
        },
        Netlink {
            cap_id: cap::CapId,
            netlink_id: u64,
            cached_sock: Option<Arc<crate::netlink::NetlinkSocketState>>,
            entry: cap::CapEntry,
            ctx: lsm::ProcessCtx,
        },
        Packet {
            cap_id: cap::CapId,
            packet_id: u64,
            cached_sock: Option<Arc<crate::packet_sock::PacketSocketState>>,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
        },
    }

    enum Step {
        Fast(FastRwLookup),
        SlowImmediate,
        SlowSocket(RawRwKind),
    }

    #[inline(never)]
    fn classify_slow_locked(
        proc: &crate::process::Process,
        fd_obj: &crate::process::FileDescriptor,
        count: usize,
        need_unix_cred: bool,
        slow_out: &mut core::mem::MaybeUninit<RwFdLookup>,
    ) -> Result<Step, SyscallError> {
        let any = fd_obj.as_any();
        if let Some(&console) = any.downcast_ref::<crate::process::ConsoleFile>() {
            slow_out.write(RwFdLookup::Console(console));
            return Ok(Step::SlowImmediate);
        }
        if count > MAX_RW_SIZE {
            slow_out.write(RwFdLookup::Other {
                is_event_timer_signal: false,
            });
            return Ok(Step::SlowImmediate);
        }
        if let Some(efd_file) = any.downcast_ref::<EventFdFile>() {
            let efd_id = efd_file.eventfd_id;
            let rights = proc
                .capability_with_entry(efd_file.cap_id_val(), |entry| {
                    if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_id) {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                })
                .map_err(|_| SyscallError::EBADF)??;
            slow_out.write(RwFdLookup::EventFd {
                id: efd_id,
                rights,
                cached: efd_file.upgrade_cached(),
            });
            return Ok(Step::SlowImmediate);
        }
        if let Some(tfd_file) = any.downcast_ref::<TimerFdFile>() {
            let tfd_id = tfd_file.timerfd_id;
            let rights = proc
                .capability_with_entry(tfd_file.cap_id_val(), |entry| {
                    if !matches!(entry.object, cap::CapObject::TimerFd(id) if id == tfd_id) {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                })
                .map_err(|_| SyscallError::EBADF)??;
            slow_out.write(RwFdLookup::TimerFd {
                id: tfd_id,
                rights,
                cached: tfd_file.upgrade_cached(),
            });
            return Ok(Step::SlowImmediate);
        }
        if let Some(sfd_file) = any.downcast_ref::<SignalFdFile>() {
            let sfd_id = sfd_file.signalfd_id;
            let rights = proc
                .capability_with_entry(sfd_file.cap_id_val(), |entry| {
                    if !matches!(entry.object, cap::CapObject::SignalFd(id) if id == sfd_id) {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                })
                .map_err(|_| SyscallError::EBADF)??;
            slow_out.write(RwFdLookup::SignalFd {
                id: sfd_id,
                rights,
                cached: sfd_file.upgrade_cached(),
            });
            return Ok(Step::SlowImmediate);
        }
        if any.downcast_ref::<PidFdFile>().is_some() {
            slow_out.write(RwFdLookup::PidFd);
            return Ok(Step::SlowImmediate);
        }
        if let Some(sock_file) = any.downcast_ref::<SocketFile>() {
            let cap_id = sock_file.cap_id_val();
            let socket_id = sock_file.socket_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::Socket(ref h) if h.socket_id == socket_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let ctx = lsm_process_ctx_from(proc)?;
            return Ok(Step::SlowSocket(RawRwKind::Inet {
                cap_id,
                socket_id,
                entry,
                caller_ns_id,
                ctx,
            }));
        }
        if let Some(unix_file) = any.downcast_ref::<UnixSocketFile>() {
            let cap_id = unix_file.cap_id_val();
            let unix_id = unix_file.unix_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
            let ctx = lsm_process_ctx_from_credentials(proc, &creds);
            let eff_ids = creds.effective_host_id_snapshot();
            drop(creds);
            let cached_sock = unix_file.cached_sock_upgrade();
            let (cred, non_root_user_ns) = if !need_unix_cred {
                (crate::unix_socket::UnixPeerCred::default(), None)
            } else if proc.user_ns.is_root() {
                (
                    crate::unix_socket::UnixPeerCred {
                        host_tgid: proc.tgid,
                        host_uid: Some(eff_ids.euid),
                        host_gid: Some(eff_ids.egid),
                    },
                    None,
                )
            } else {
                (
                    crate::unix_socket::UnixPeerCred {
                        host_tgid: proc.tgid,
                        host_uid: None,
                        host_gid: None,
                    },
                    Some(proc.user_ns.clone()),
                )
            };
            return Ok(Step::SlowSocket(RawRwKind::Unix {
                cap_id,
                unix_id,
                cached_sock,
                entry,
                caller_ns_id,
                ctx,
                cred,
                eff_ids,
                non_root_user_ns,
            }));
        }
        if let Some(nl_file) = any.downcast_ref::<NetlinkSocketFile>() {
            let cap_id = nl_file.cap_id_val();
            let netlink_id = nl_file.netlink_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::NetlinkSocket(ref h) if h.socket_id == netlink_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let ctx = lsm_process_ctx_from(proc)?;
            let cached_sock = nl_file.cached_sock_upgrade();
            return Ok(Step::SlowSocket(RawRwKind::Netlink {
                cap_id,
                netlink_id,
                cached_sock,
                entry,
                ctx,
            }));
        }
        if let Some(pkt_file) = any.downcast_ref::<PacketSocketFile>() {
            let cap_id = pkt_file.cap_id_val();
            let packet_id = pkt_file.packet_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let ctx = lsm_process_ctx_from(proc)?;
            let cached_sock = pkt_file.cached_sock_upgrade();
            return Ok(Step::SlowSocket(RawRwKind::Packet {
                cap_id,
                packet_id,
                cached_sock,
                entry,
                caller_ns_id,
                ctx,
            }));
        }
        if let Some(vf) = any.downcast_ref::<super::vsock_sock::VsockSocketFile>() {
            let resolved = super::vsock_sock::resolve_vsock_from_locked_proc(proc, vf)?;
            slow_out.write(RwFdLookup::Vsock(resolved));
            return Ok(Step::SlowImmediate);
        }
        if let Some(direct) = fd_obj.direct_rw_arm() {
            slow_out.write(RwFdLookup::Direct(direct));
        } else {
            slow_out.write(RwFdLookup::Other {
                is_event_timer_signal: false,
            });
        }
        Ok(Step::SlowImmediate)
    }

    let allow_fast = count > 0 && count <= fast_max_count;
    let mut probe_proc = |proc: &crate::process::Process| -> Result<Step, SyscallError> {
        let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        if allow_fast {
            if let Some(direct) = fd_obj.direct_rw_arm() {
                return Ok(Step::Fast(FastRwLookup::Direct(direct)));
            }
            let any = fd_obj.as_any();
            if let Some(vf) = any.downcast_ref::<super::vsock_sock::VsockSocketFile>() {
                let resolved = super::vsock_sock::resolve_vsock_from_locked_proc(proc, vf)?;
                slow_out.write(RwFdLookup::Vsock(resolved));
                return Ok(Step::SlowImmediate);
            }
            if let Some(efd_file) = any.downcast_ref::<EventFdFile>() {
                let efd_id = efd_file.eventfd_id;
                let rights = proc
                    .capability_with_entry(efd_file.cap_id_val(), |entry| {
                        if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_id) {
                            return Err(SyscallError::EBADF);
                        }
                        Ok(entry.rights)
                    })
                    .map_err(|_| SyscallError::EBADF)??;
                return Ok(Step::Fast(FastRwLookup::EventFd {
                    id: efd_id,
                    rights,
                    cached: efd_file.upgrade_cached(),
                }));
            }
            if let Some(tfd_file) = any.downcast_ref::<TimerFdFile>() {
                let tfd_id = tfd_file.timerfd_id;
                let rights = proc
                    .capability_with_entry(tfd_file.cap_id_val(), |entry| {
                        if !matches!(entry.object, cap::CapObject::TimerFd(id) if id == tfd_id) {
                            return Err(SyscallError::EBADF);
                        }
                        Ok(entry.rights)
                    })
                    .map_err(|_| SyscallError::EBADF)??;
                return Ok(Step::Fast(FastRwLookup::TimerFd {
                    id: tfd_id,
                    rights,
                    cached: tfd_file.upgrade_cached(),
                }));
            }
            if let Some(sfd_file) = any.downcast_ref::<SignalFdFile>() {
                let sfd_id = sfd_file.signalfd_id;
                let rights = proc
                    .capability_with_entry(sfd_file.cap_id_val(), |entry| {
                        if !matches!(entry.object, cap::CapObject::SignalFd(id) if id == sfd_id) {
                            return Err(SyscallError::EBADF);
                        }
                        Ok(entry.rights)
                    })
                    .map_err(|_| SyscallError::EBADF)??;
                return Ok(Step::Fast(FastRwLookup::SignalFd {
                    id: sfd_id,
                    rights,
                    cached: sfd_file.upgrade_cached(),
                }));
            }
        }
        classify_slow_locked(proc, &fd_obj, count, need_unix_cred, slow_out)
    };

    let step = match entry_proc {
        Some(p) => {
            let proc = p.lock();
            probe_proc(&proc)?
        }
        None => {
            let cpu = cpu_local::current_cpu_id();
            let pid = crate::process::current_pid_on_cpu(cpu).ok_or(SyscallError::ESRCH)?;
            crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| probe_proc(proc))
                .ok_or(SyscallError::ESRCH)??
        }
    };

    match step {
        Step::Fast(fast) => Ok(Some(fast)),
        Step::SlowImmediate => Ok(None),
        Step::SlowSocket(RawRwKind::Inet {
            cap_id,
            socket_id,
            entry,
            caller_ns_id,
            ctx,
        }) => {
            let socket = net::socket_table()
                .get(socket_id)
                .ok_or(SyscallError::EBADF)?;
            if socket.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = (socket.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
            slow_out.write(RwFdLookup::Socket(ResolvedSocketFd::Inet {
                cap_id,
                entry,
                socket,
                nonblock,
                ctx,
            }));
            Ok(None)
        }
        Step::SlowSocket(RawRwKind::Unix {
            cap_id,
            unix_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
            mut cred,
            eff_ids,
            non_root_user_ns,
        }) => {
            let sock = match cached_sock {
                Some(s) => s,
                None => crate::unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?,
            };
            if sock.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = (sock.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
            if let Some(user_ns) = non_root_user_ns {
                let (host_uid, host_gid) = eff_ids.host_effective_ids(&user_ns);
                cred.host_uid = host_uid;
                cred.host_gid = host_gid;
            }
            slow_out.write(RwFdLookup::Socket(ResolvedSocketFd::Unix {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                cred,
            }));
            Ok(None)
        }
        Step::SlowSocket(RawRwKind::Netlink {
            cap_id,
            netlink_id,
            cached_sock,
            entry,
            ctx,
        }) => {
            let sock = match cached_sock {
                Some(s) => s,
                None => {
                    crate::netlink::get_netlink_socket(netlink_id).ok_or(SyscallError::EBADF)?
                }
            };
            let nonblock = sock.is_nonblocking();
            slow_out.write(RwFdLookup::Socket(ResolvedSocketFd::Netlink {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            }));
            Ok(None)
        }
        Step::SlowSocket(RawRwKind::Packet {
            cap_id,
            packet_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
        }) => {
            let sock = match cached_sock {
                Some(s) => s,
                None => {
                    crate::packet_sock::get_packet_socket(packet_id).ok_or(SyscallError::EBADF)?
                }
            };
            if sock.net_ns_id() != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = sock.is_nonblocking();
            slow_out.write(RwFdLookup::Socket(ResolvedSocketFd::Packet {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            }));
            Ok(None)
        }
    }
}

pub(super) enum RwFdLookup {
    Console(crate::process::ConsoleFile),
    Socket(ResolvedSocketFd),
    Vsock(super::vsock_sock::ResolvedVsockFd),
    Direct(crate::poll::OwnedDirectRw),
    EventFd {
        id: u64,
        rights: cap::CapRights,
        cached: Option<Arc<crate::event_fd::EventFdInstance>>,
    },
    TimerFd {
        id: u64,
        rights: cap::CapRights,
        cached: Option<Arc<crate::event_fd::TimerFdInstance>>,
    },
    SignalFd {
        id: u64,
        rights: cap::CapRights,
        cached: Option<Arc<crate::event_fd::SignalFdInstance>>,
    },
    PidFd,
    Other {
        is_event_timer_signal: bool,
    },
}

/// Single-lock FD classifier for `sys_read`/`sys_write`: distinguishes console,
/// AF_INET/AF_UNIX sockets (including cap, net_ns, LSM ctx, and UNIX creds),
/// event/timer/signal FDs, and generic file/pipe FDs in ONE `Process` lock.
pub(super) fn classify_rw_fd_unified(
    fd: i32,
    count: usize,
    entry_proc: Option<&ProcessArc>,
    need_unix_cred: bool,
) -> Result<RwFdLookup, SyscallError> {
    enum RawRwKind {
        Inet {
            cap_id: cap::CapId,
            socket_id: u64,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
        },
        Unix {
            cap_id: cap::CapId,
            unix_id: u64,
            cached_sock: Option<Arc<crate::unix_socket::UnixSocketState>>,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
            cred: crate::unix_socket::UnixPeerCred,
            eff_ids: crate::process::EffectiveHostIdSnapshot,
            non_root_user_ns: Option<Arc<crate::user_namespace::UserNamespace>>,
        },
        Netlink {
            cap_id: cap::CapId,
            netlink_id: u64,
            cached_sock: Option<Arc<crate::netlink::NetlinkSocketState>>,
            entry: cap::CapEntry,
            ctx: lsm::ProcessCtx,
        },
        Packet {
            cap_id: cap::CapId,
            packet_id: u64,
            cached_sock: Option<Arc<crate::packet_sock::PacketSocketState>>,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
        },
    }

    enum ClassifyOutcome {
        Immediate(RwFdLookup),
        SocketRaw(RawRwKind),
    }

    let classify_locked = |process: &ProcessArc| -> Result<ClassifyOutcome, SyscallError> {
        let proc = process.lock();
        let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        // Fast path: regular files & pipes implement `direct_rw_arm()`, skipping
        // 7 rare `downcast_ref` TypeId checks on the hottest read/write paths.
        if count > 0 && count <= MAX_RW_SIZE {
            if let Some(direct) = fd_obj.direct_rw_arm() {
                return Ok(ClassifyOutcome::Immediate(RwFdLookup::Direct(direct)));
            }
        }
        let any = fd_obj.as_any();
        if let Some(vf) = any.downcast_ref::<super::vsock_sock::VsockSocketFile>() {
            let resolved = super::vsock_sock::resolve_vsock_from_locked_proc(&proc, vf)?;
            return Ok(ClassifyOutcome::Immediate(RwFdLookup::Vsock(resolved)));
        }
        if let Some(&console) = any.downcast_ref::<crate::process::ConsoleFile>() {
            return Ok(ClassifyOutcome::Immediate(RwFdLookup::Console(console)));
        }
        if count > MAX_RW_SIZE {
            return Ok(ClassifyOutcome::Immediate(RwFdLookup::Other {
                is_event_timer_signal: false,
            }));
        }
        if let Some(efd_file) = any.downcast_ref::<EventFdFile>() {
            let efd_id = efd_file.eventfd_id;
            let rights = proc
                .capability_with_entry(efd_file.cap_id_val(), |entry| {
                    if !matches!(entry.object, cap::CapObject::EventFd(id) if id == efd_id) {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                })
                .map_err(|_| SyscallError::EBADF)??;
            return Ok(ClassifyOutcome::Immediate(RwFdLookup::EventFd {
                id: efd_id,
                rights,
                cached: efd_file.upgrade_cached(),
            }));
        }
        if let Some(tfd_file) = any.downcast_ref::<TimerFdFile>() {
            let tfd_id = tfd_file.timerfd_id;
            let rights = proc
                .capability_with_entry(tfd_file.cap_id_val(), |entry| {
                    if !matches!(entry.object, cap::CapObject::TimerFd(id) if id == tfd_id) {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                })
                .map_err(|_| SyscallError::EBADF)??;
            return Ok(ClassifyOutcome::Immediate(RwFdLookup::TimerFd {
                id: tfd_id,
                rights,
                cached: tfd_file.upgrade_cached(),
            }));
        }
        if let Some(sfd_file) = any.downcast_ref::<SignalFdFile>() {
            let sfd_id = sfd_file.signalfd_id;
            let rights = proc
                .capability_with_entry(sfd_file.cap_id_val(), |entry| {
                    if !matches!(entry.object, cap::CapObject::SignalFd(id) if id == sfd_id) {
                        return Err(SyscallError::EBADF);
                    }
                    Ok(entry.rights)
                })
                .map_err(|_| SyscallError::EBADF)??;
            return Ok(ClassifyOutcome::Immediate(RwFdLookup::SignalFd {
                id: sfd_id,
                rights,
                cached: sfd_file.upgrade_cached(),
            }));
        }
        if let Some(pfd_file) = any.downcast_ref::<PidFdFile>() {
            let pfd_id = pfd_file.pidfd_id;
            let entry = proc
                .capability_lookup(pfd_file.cap_id_val())
                .map_err(|_| SyscallError::EBADF)?;
            if !matches!(entry.object, cap::CapObject::PidFd(id) if id == pfd_id) {
                return Err(SyscallError::EBADF);
            }
            return Ok(ClassifyOutcome::Immediate(RwFdLookup::PidFd));
        }
        if count == 0 {
            return Ok(ClassifyOutcome::Immediate(RwFdLookup::Other {
                is_event_timer_signal: false,
            }));
        }
        if let Some(sock_file) = any.downcast_ref::<SocketFile>() {
            let cap_id = sock_file.cap_id_val();
            let socket_id = sock_file.socket_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::Socket(ref h) if h.socket_id == socket_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let ctx = lsm_process_ctx_from(&proc)?;
            Ok(ClassifyOutcome::SocketRaw(RawRwKind::Inet {
                cap_id,
                socket_id,
                entry,
                caller_ns_id,
                ctx,
            }))
        } else if let Some(unix_file) = any.downcast_ref::<UnixSocketFile>() {
            let cap_id = unix_file.cap_id_val();
            let unix_id = unix_file.unix_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
            let ctx = lsm_process_ctx_from_credentials(&proc, &creds);
            let eff_ids = creds.effective_host_id_snapshot();
            drop(creds);
            let cached_sock = unix_file.cached_sock_upgrade();
            let (cred, non_root_user_ns) = if !need_unix_cred {
                (crate::unix_socket::UnixPeerCred::default(), None)
            } else if proc.user_ns.is_root() {
                (
                    crate::unix_socket::UnixPeerCred {
                        host_tgid: proc.tgid,
                        host_uid: Some(eff_ids.euid),
                        host_gid: Some(eff_ids.egid),
                    },
                    None,
                )
            } else {
                (
                    crate::unix_socket::UnixPeerCred {
                        host_tgid: proc.tgid,
                        host_uid: None,
                        host_gid: None,
                    },
                    Some(proc.user_ns.clone()),
                )
            };
            Ok(ClassifyOutcome::SocketRaw(RawRwKind::Unix {
                cap_id,
                unix_id,
                cached_sock,
                entry,
                caller_ns_id,
                ctx,
                cred,
                eff_ids,
                non_root_user_ns,
            }))
        } else if let Some(nl_file) = any.downcast_ref::<NetlinkSocketFile>() {
            let cap_id = nl_file.cap_id_val();
            let netlink_id = nl_file.netlink_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::NetlinkSocket(ref h) if h.socket_id == netlink_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let ctx = lsm_process_ctx_from(&proc)?;
            let cached_sock = nl_file.cached_sock_upgrade();
            Ok(ClassifyOutcome::SocketRaw(RawRwKind::Netlink {
                cap_id,
                netlink_id,
                cached_sock,
                entry,
                ctx,
            }))
        } else if let Some(pkt_file) = any.downcast_ref::<PacketSocketFile>() {
            let cap_id = pkt_file.cap_id_val();
            let packet_id = pkt_file.packet_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let ctx = lsm_process_ctx_from(&proc)?;
            let cached_sock = pkt_file.cached_sock_upgrade();
            Ok(ClassifyOutcome::SocketRaw(RawRwKind::Packet {
                cap_id,
                packet_id,
                cached_sock,
                entry,
                caller_ns_id,
                ctx,
            }))
        } else if let Some(vf) = any.downcast_ref::<super::vsock_sock::VsockSocketFile>() {
            let resolved = super::vsock_sock::resolve_vsock_from_locked_proc(&proc, vf)?;
            Ok(ClassifyOutcome::Immediate(RwFdLookup::Vsock(resolved)))
        } else if let Some(direct) = fd_obj.direct_rw_arm() {
            Ok(ClassifyOutcome::Immediate(RwFdLookup::Direct(direct)))
        } else {
            Ok(ClassifyOutcome::Immediate(RwFdLookup::Other {
                is_event_timer_signal: false,
            }))
        }
    };

    let raw = match match entry_proc {
        Some(p) => classify_locked(p)?,
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            crate::process::with_process_ref(pid, classify_locked).ok_or(SyscallError::ESRCH)??
        }
    } {
        ClassifyOutcome::Immediate(lookup) => return Ok(lookup),
        ClassifyOutcome::SocketRaw(raw) => raw,
    };

    match raw {
        RawRwKind::Inet {
            cap_id,
            socket_id,
            entry,
            caller_ns_id,
            ctx,
        } => {
            let socket = net::socket_table()
                .get(socket_id)
                .ok_or(SyscallError::EBADF)?;
            if socket.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = (socket.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
            Ok(RwFdLookup::Socket(ResolvedSocketFd::Inet {
                cap_id,
                entry,
                socket,
                nonblock,
                ctx,
            }))
        }
        RawRwKind::Unix {
            cap_id,
            unix_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
            mut cred,
            eff_ids,
            non_root_user_ns,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => crate::unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?,
            };
            if sock.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = (sock.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
            if let Some(user_ns) = non_root_user_ns {
                let (host_uid, host_gid) = eff_ids.host_effective_ids(&user_ns);
                cred.host_uid = host_uid;
                cred.host_gid = host_gid;
            }
            Ok(RwFdLookup::Socket(ResolvedSocketFd::Unix {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                cred,
            }))
        }
        RawRwKind::Netlink {
            cap_id,
            netlink_id,
            cached_sock,
            entry,
            ctx,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => {
                    crate::netlink::get_netlink_socket(netlink_id).ok_or(SyscallError::EBADF)?
                }
            };
            let nonblock = sock.is_nonblocking();
            Ok(RwFdLookup::Socket(ResolvedSocketFd::Netlink {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            }))
        }
        RawRwKind::Packet {
            cap_id,
            packet_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => {
                    crate::packet_sock::get_packet_socket(packet_id).ok_or(SyscallError::EBADF)?
                }
            };
            if sock.net_ns_id() != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = sock.is_nonblocking();
            Ok(RwFdLookup::Socket(ResolvedSocketFd::Packet {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            }))
        }
    }
}

enum SocketFdSource<'a> {
    ByNum(i32),
    ByFile(&'a FileDescriptor),
}

pub(super) fn resolve_socket_fd_unified(
    fd: i32,
    entry_proc: Option<&ProcessArc>,
    need_unix_cred: bool,
) -> Result<SocketFdLookup, SyscallError> {
    resolve_socket_fd_unified_inner(SocketFdSource::ByNum(fd), None, entry_proc, need_unix_cred)
}

fn resolve_socket_fd_unified_inner(
    source: SocketFdSource<'_>,
    fallback_cap: Option<&cap::CapEntry>,
    entry_proc: Option<&ProcessArc>,
    need_unix_cred: bool,
) -> Result<SocketFdLookup, SyscallError> {
    let owned_proc;
    let process = match entry_proc {
        Some(p) => p,
        None => {
            let pid = current_pid().ok_or(SyscallError::ESRCH)?;
            owned_proc = get_process(pid).ok_or(SyscallError::ESRCH)?;
            &owned_proc
        }
    };

    let lookup_cap = |proc: &crate::process::Process,
                      cap_id: cap::CapId|
     -> Result<cap::CapEntry, SyscallError> {
        match proc.capability_lookup(cap_id) {
            Ok(entry) => Ok(entry),
            Err(err) => match fallback_cap {
                Some(captured) => Ok(cap::CapEntry::with_flags(
                    captured.object.clone(),
                    captured.rights,
                    captured.flags,
                )),
                None => Err(cap_error_to_syscall(err)),
            },
        }
    };

    enum RawFdKind {
        Inet {
            cap_id: cap::CapId,
            socket_id: u64,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
        },
        Unix {
            cap_id: cap::CapId,
            unix_id: u64,
            cached_sock: Option<Arc<crate::unix_socket::UnixSocketState>>,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
            cred: crate::unix_socket::UnixPeerCred,
            eff_ids: crate::process::EffectiveHostIdSnapshot,
            non_root_user_ns: Option<Arc<crate::user_namespace::UserNamespace>>,
        },
        Netlink {
            cap_id: cap::CapId,
            netlink_id: u64,
            cached_sock: Option<Arc<crate::netlink::NetlinkSocketState>>,
            entry: cap::CapEntry,
            ctx: lsm::ProcessCtx,
        },
        Packet {
            cap_id: cap::CapId,
            packet_id: u64,
            cached_sock: Option<Arc<crate::packet_sock::PacketSocketState>>,
            entry: cap::CapEntry,
            caller_ns_id: cap::NamespaceId,
            ctx: lsm::ProcessCtx,
        },
        Vsock(super::vsock_sock::ResolvedVsockFd),
    }

    let raw = {
        let proc = process.lock();
        let fd_ref;
        let fd_obj: &FileDescriptor = match source {
            SocketFdSource::ByNum(fd) => match proc.get_fd(fd) {
                Some(f) => {
                    fd_ref = f;
                    &*fd_ref
                }
                None => return Ok(SocketFdLookup::NotFound),
            },
            SocketFdSource::ByFile(f) => f,
        };
        if let Some(sock_file) = fd_obj.as_any().downcast_ref::<SocketFile>() {
            let cap_id = sock_file.cap_id_val();
            let socket_id = sock_file.socket_id;
            let entry = lookup_cap(&proc, cap_id)?;
            match &entry.object {
                cap::CapObject::Socket(ref h) if h.socket_id == socket_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let ctx = lsm_process_ctx_from(&proc)?;
            RawFdKind::Inet {
                cap_id,
                socket_id,
                entry,
                caller_ns_id,
                ctx,
            }
        } else if let Some(unix_file) = fd_obj.as_any().downcast_ref::<UnixSocketFile>() {
            let cap_id = unix_file.cap_id_val();
            let unix_id = unix_file.unix_id;
            let entry = lookup_cap(&proc, cap_id)?;
            match &entry.object {
                cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
            let ctx = lsm_process_ctx_from_credentials(&proc, &creds);
            let eff_ids = creds.effective_host_id_snapshot();
            drop(creds);
            let cached_sock = unix_file.cached_sock_upgrade();
            let (cred, non_root_user_ns) = if !need_unix_cred {
                (crate::unix_socket::UnixPeerCred::default(), None)
            } else if proc.user_ns.is_root() {
                (
                    crate::unix_socket::UnixPeerCred {
                        host_tgid: proc.tgid,
                        host_uid: Some(eff_ids.euid),
                        host_gid: Some(eff_ids.egid),
                    },
                    None,
                )
            } else {
                (
                    crate::unix_socket::UnixPeerCred {
                        host_tgid: proc.tgid,
                        host_uid: None,
                        host_gid: None,
                    },
                    Some(proc.user_ns.clone()),
                )
            };
            RawFdKind::Unix {
                cap_id,
                unix_id,
                cached_sock,
                entry,
                caller_ns_id,
                ctx,
                cred,
                eff_ids,
                non_root_user_ns,
            }
        } else if let Some(nl_file) = fd_obj.as_any().downcast_ref::<NetlinkSocketFile>() {
            let cap_id = nl_file.cap_id_val();
            let netlink_id = nl_file.netlink_id;
            let entry = lookup_cap(&proc, cap_id)?;
            match &entry.object {
                cap::CapObject::NetlinkSocket(ref h) if h.socket_id == netlink_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let ctx = lsm_process_ctx_from(&proc)?;
            // Lock-free Weak::upgrade only; Arc drops strictly outside `process.lock()`.
            let cached_sock = nl_file.cached_sock_upgrade();
            RawFdKind::Netlink {
                cap_id,
                netlink_id,
                cached_sock,
                entry,
                ctx,
            }
        } else if let Some(pkt_file) = fd_obj.as_any().downcast_ref::<PacketSocketFile>() {
            let cap_id = pkt_file.cap_id_val();
            let packet_id = pkt_file.packet_id;
            let entry = lookup_cap(&proc, cap_id)?;
            match &entry.object {
                cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let ctx = lsm_process_ctx_from(&proc)?;
            let cached_sock = pkt_file.cached_sock_upgrade();
            RawFdKind::Packet {
                cap_id,
                packet_id,
                cached_sock,
                entry,
                caller_ns_id,
                ctx,
            }
        } else if let Some(vf) = fd_obj
            .as_any()
            .downcast_ref::<super::vsock_sock::VsockSocketFile>()
        {
            RawFdKind::Vsock(
                super::vsock_sock::resolve_vsock_from_locked_proc_with_fallback(
                    &proc,
                    vf,
                    fallback_cap,
                )?,
            )
        } else {
            return Ok(SocketFdLookup::NotSocket);
        }
    };

    match raw {
        RawFdKind::Inet {
            cap_id,
            socket_id,
            entry,
            caller_ns_id,
            ctx,
        } => {
            let socket = net::socket_table()
                .get(socket_id)
                .ok_or(SyscallError::EBADF)?;
            if socket.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = (socket.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
            Ok(SocketFdLookup::Resolved(ResolvedSocketFd::Inet {
                cap_id,
                entry,
                socket,
                nonblock,
                ctx,
            }))
        }
        RawFdKind::Unix {
            cap_id,
            unix_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
            mut cred,
            eff_ids,
            non_root_user_ns,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => crate::unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?,
            };
            if sock.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = (sock.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
            if let Some(user_ns) = non_root_user_ns {
                let (host_uid, host_gid) = eff_ids.host_effective_ids(&user_ns);
                cred.host_uid = host_uid;
                cred.host_gid = host_gid;
            }
            Ok(SocketFdLookup::Resolved(ResolvedSocketFd::Unix {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                cred,
            }))
        }
        RawFdKind::Netlink {
            cap_id,
            netlink_id,
            cached_sock,
            entry,
            ctx,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => {
                    crate::netlink::get_netlink_socket(netlink_id).ok_or(SyscallError::EBADF)?
                }
            };
            let nonblock = sock.is_nonblocking();
            Ok(SocketFdLookup::Resolved(ResolvedSocketFd::Netlink {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            }))
        }
        RawFdKind::Packet {
            cap_id,
            packet_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => {
                    crate::packet_sock::get_packet_socket(packet_id).ok_or(SyscallError::EBADF)?
                }
            };
            if sock.net_ns_id() != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = sock.is_nonblocking();
            Ok(SocketFdLookup::Resolved(ResolvedSocketFd::Packet {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            }))
        }
        RawFdKind::Vsock(vsock) => Ok(SocketFdLookup::Resolved(ResolvedSocketFd::Vsock(vsock))),
    }
}

#[inline(never)]
pub(super) fn sys_sendto(
    fd: i32,
    buf: *const u8,
    len: usize,
    flags: i32,
    dest_addr: *const SockAddrIn,
    addrlen: u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let resolved = match resolve_socket_fd_unified(fd, entry_proc, true)? {
        SocketFdLookup::NotFound => return Err(SyscallError::EBADF),
        SocketFdLookup::NotSocket => return Err(SyscallError::ENOTSOCK),
        SocketFdLookup::Resolved(r) => r,
    };
    sys_sendto_resolved(resolved, buf, len, flags, dest_addr, addrlen)
}

#[inline(never)]
pub(super) fn sys_sendto_resolved(
    resolved: ResolvedSocketFd,
    buf: *const u8,
    len: usize,
    flags: i32,
    dest_addr: *const SockAddrIn,
    addrlen: u32,
) -> SyscallResult {
    let flag_bits = flags as u32;
    let (cap_id, entry, socket, nonblock, ctx) = match resolved {
        ResolvedSocketFd::Vsock(vsock) => {
            return super::vsock_sock::sys_vsock_sendto(&vsock, buf, len, flag_bits);
        }
        ResolvedSocketFd::Unix {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx,
            cred,
        } => {
            return sys_unix_sendto_resolved(
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                cred,
                buf,
                len,
                flag_bits,
                dest_addr as *const u8,
                addrlen,
            );
        }
        ResolvedSocketFd::Netlink {
            cap_id,
            entry,
            sock,
            nonblock: _,
            ctx: _,
        } => {
            return sys_netlink_sendto(
                cap_id,
                entry,
                sock,
                buf,
                len,
                flag_bits,
                dest_addr as *const u8,
                addrlen,
            );
        }
        ResolvedSocketFd::Packet {
            cap_id,
            entry,
            sock,
            nonblock: _,
            ctx: _,
        } => {
            if !entry.rights.allows(cap::CapRights::WRITE) {
                return Err(SyscallError::EACCES);
            }
            return sys_packet_sendto(
                cap_id,
                sock,
                buf,
                len,
                flag_bits,
                dest_addr as *const u8,
                addrlen,
            );
        }
        ResolvedSocketFd::Inet {
            cap_id,
            entry,
            socket,
            nonblock,
            ctx,
        } => (cap_id, entry, socket, nonblock, ctx),
    };
    // Determine socket type
    let is_tcp = socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp;
    let is_udp = socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp;
    let allowed_flags = if is_tcp {
        MSG_DONTWAIT | MSG_NOSIGNAL | MSG_FASTOPEN | MSG_ZEROCOPY
    } else {
        MSG_DONTWAIT | MSG_NOSIGNAL | MSG_ZEROCOPY
    };
    if flag_bits & !allowed_flags != 0 {
        return Err(SyscallError::EINVAL);
    }

    // Check WRITE right
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }

    if !is_tcp && !is_udp {
        return Err(SyscallError::EOPNOTSUPP);
    }

    let zerocopy_active = (flag_bits & MSG_ZEROCOPY) != 0 && socket.zerocopy();
    if zerocopy_active && len > 0 && !socket.can_accept_zerocopy_completion() {
        return Err(SyscallError::ENOBUFS);
    }
    let tx_flags = flag_bits & !MSG_ZEROCOPY;
    let send_res: SyscallResult = (|| {
        // TCP (or connected AF_INET6 UDP): send() semantics when dest_addr is NULL
        if dest_addr.is_null() {
            if (flag_bits & MSG_FASTOPEN) != 0 {
                return Err(SyscallError::EDESTADDRREQ);
            }
            if is_udp && socket.domain == net::SocketDomain::Inet6 {
                let Some((rip6, rport, rscope, rscope_stale)) = socket.remote_v6_for_send() else {
                    return Err(SyscallError::EDESTADDRREQ);
                };
                if rscope_stale {
                    return Err(SyscallError::ENODEV);
                }
                if len > UDP_MAX_PAYLOAD {
                    return Err(SyscallError::EMSGSIZE);
                }
                let dst_ip6 = net::Ipv6Addr(rip6);
                if len == 0 {
                    if let Some(v4) = dst_ip6.to_ipv4_mapped() {
                        if socket.ipv6_v6only() {
                            return Err(SyscallError::ENETUNREACH);
                        }
                        return send_udp_payload(&socket, &ctx, cap_id, v4, rport, &[]);
                    }
                    return net::socket_table()
                        .send_udp_v6_loopback_opts(
                            &socket,
                            &ctx,
                            cap_id,
                            dst_ip6,
                            rport,
                            net::UdpV6SendOpts {
                                scope_id: Some(rscope),
                                connected_scope: true,
                                ..net::UdpV6SendOpts::default()
                            },
                            &[],
                        )
                        .map_err(socket_error_to_syscall);
                }
                validate_user_ptr(buf, len)?;
                let mut data = try_admitted_zeroed_buffer(mm::HeapClass::SocketPayload, len)?;
                copy_from_user(&mut data, buf)?;
                if let Some(v4) = dst_ip6.to_ipv4_mapped() {
                    if socket.ipv6_v6only() {
                        return Err(SyscallError::ENETUNREACH);
                    }
                    return send_udp_payload(&socket, &ctx, cap_id, v4, rport, &data);
                }
                return net::socket_table()
                    .send_udp_v6_loopback_opts(
                        &socket,
                        &ctx,
                        cap_id,
                        dst_ip6,
                        rport,
                        net::UdpV6SendOpts {
                            scope_id: Some(rscope),
                            connected_scope: true,
                            ..net::UdpV6SendOpts::default()
                        },
                        &data,
                    )
                    .map_err(socket_error_to_syscall);
            }
            if is_udp && socket.domain == net::SocketDomain::Inet4 {
                let (Some(rip), Some(rport)) = (socket.remote_ip(), socket.remote_port()) else {
                    return Err(SyscallError::EDESTADDRREQ);
                };
                if len > UDP_MAX_PAYLOAD {
                    return Err(SyscallError::EMSGSIZE);
                }
                let dst_ip = normalize_v4_dst_ip(net::Ipv4Addr(rip));
                if len == 0 {
                    return send_udp_payload(&socket, &ctx, cap_id, dst_ip, rport, &[]);
                }
                validate_user_ptr(buf, len)?;
                let mut data = try_admitted_zeroed_buffer(mm::HeapClass::SocketPayload, len)?;
                copy_from_user(&mut data, buf)?;
                return send_udp_payload(&socket, &ctx, cap_id, dst_ip, rport, &data);
            }
            if !is_tcp {
                return Err(SyscallError::EDESTADDRREQ);
            }

            // POSIX/Linux SOCK_STREAM: clamp large stream writes to a single
            // bounded chunk (`TCP_MAX_SEND_SIZE`) and return the bytes sent
            // instead of failing with `EMSGSIZE` (fixes `iperf3` 128 KiB blocks).
            let send_len = len.min(net::tcp::TCP_MAX_SEND_SIZE);

            // REVIEW FIX: zero-length TCP send is successful only after
            // flags, fd kind, capability generation, namespace, rights, socket
            // type, connection state, and LSM validation. The net-layer connected
            // fast path remains allocation-free and does not mutate TCP state.
            if send_len == 0 {
                if is_native_v6_peer(&socket) {
                    return net::socket_table()
                        .tcp_v6_send_loopback(&socket, &ctx, cap_id, &[])
                        .map_err(socket_error_to_syscall);
                }
                let (bytes_sent, segments) = net::socket_table()
                    .tcp_send(&socket, &ctx, cap_id, &[])
                    .map_err(socket_error_to_syscall)?;
                debug_assert_eq!(bytes_sent, 0);
                debug_assert!(segments.is_empty());
                return Ok(0);
            }

            // Copy payload from user space.
            // Use a 1536 B stack buffer (covering full 1500 B Ethernet MTU / 1460 B TCP MSS)
            // to avoid per-write heap allocation on hot small/MTU stream writes without
            // pinning 4 KiB on the kernel stack across deep TCP/veth/XDP/audit call chains.
            validate_user_ptr(buf, send_len)?;
            const TCP_SEND_STACK_BUF: usize = 1536;
            if send_len <= TCP_SEND_STACK_BUF {
                let mut stack_raw = core::mem::MaybeUninit::<[u8; TCP_SEND_STACK_BUF]>::uninit();
                // SAFETY: `copy_from_user` writes all `send_len` bytes before returning `Ok(())`.
                // lint-repr-c-copy: allow (u8 byte staging buffer written by copy_from_user, no struct padding)
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(stack_raw.as_mut_ptr() as *mut u8, send_len)
                };
                copy_from_user(dst, buf)?;
                return send_tcp_payload(&socket, &ctx, cap_id, dst, nonblock, tx_flags);
            }
            // Syscall copy staging competes with retained socket payloads
            // in the same aggregate class. Its owner releases only after the net
            // send path returns and the Vec backing has been deallocated.
            let mut data = try_admitted_zeroed_buffer(mm::HeapClass::SocketPayload, send_len)?;
            copy_from_user(&mut data, buf)?;

            return send_tcp_payload(&socket, &ctx, cap_id, &data, nonblock, tx_flags);
        }

        // TCP with MSG_FASTOPEN + dest_addr: initiate TFO connect with initial SYN data
        // on cookie cache hit (RFC 7413), rejecting already-connected/connecting sockets.
        if is_tcp && (tx_flags & MSG_FASTOPEN) != 0 {
            let data = if len > 0 {
                if len > net::TCP_MAX_SEND_SIZE {
                    return Err(SyscallError::EMSGSIZE);
                }
                validate_user_ptr(buf, len)?;
                let mut d = try_admitted_zeroed_buffer(mm::HeapClass::SocketPayload, len)?;
                copy_from_user(&mut d, buf)?;
                Some(d)
            } else {
                None
            };
            let slice: &[u8] = data.as_deref().map_or(&[], |v| v.as_slice());
            return send_tcp_fastopen_to_addr(
                &entry,
                &socket,
                &ctx,
                cap_id,
                dest_addr as *const u8,
                addrlen,
                slice,
                nonblock,
                tx_flags,
            );
        }

        // Non-TCP with dest_addr: must be UDP
        if !is_udp {
            return Err(SyscallError::EOPNOTSUPP);
        }

        // UDP size check
        if len > UDP_MAX_PAYLOAD {
            return Err(SyscallError::EMSGSIZE);
        }

        // Check BIND right if socket is not already bound.
        // Auto-bind in sendto requires BIND capability to prevent capability bypass.
        let is_bound = socket.local_port().is_some();
        if !is_bound && !entry.rights.allows(cap::CapRights::BIND) {
            // Socket not bound and no BIND right - cannot auto-bind
            return Err(SyscallError::EACCES);
        }

        if socket.domain == net::SocketDomain::Inet6 {
            let dest6 = read_sockaddr_in6(dest_addr as *const u8, addrlen)?;
            if dest6.sin6_family != AF_INET6 as u16 {
                return Err(SyscallError::EAFNOSUPPORT);
            }
            let dst_port = dest6.port();
            if dst_port == 0 {
                return Err(SyscallError::EINVAL);
            }
            let dst_ip6 = net::Ipv6Addr(dest6.sin6_addr);
            if let Some(v4) = dst_ip6.to_ipv4_mapped() {
                if socket.ipv6_v6only() {
                    return Err(SyscallError::ENETUNREACH);
                }
                let v4 = normalize_v4_dst_ip(v4);
                if len == 0 {
                    return send_udp_payload(&socket, &ctx, cap_id, v4, dst_port, &[]);
                }
                validate_user_ptr(buf, len)?;
                let mut data = try_admitted_zeroed_buffer(mm::HeapClass::SocketPayload, len)?;
                copy_from_user(&mut data, buf)?;
                return send_udp_payload(&socket, &ctx, cap_id, v4, dst_port, &data);
            }
            if dest6.sin6_scope_id != 0 {
                let _ = resolve_ifindex_primary_ip_in_ns(socket.net_ns_id.0, dest6.sin6_scope_id)?;
            }
            if len == 0 {
                return net::socket_table()
                    .send_udp_v6_loopback_scoped(
                        &socket,
                        &ctx,
                        cap_id,
                        dst_ip6,
                        dst_port,
                        Some(dest6.sin6_scope_id),
                        &[],
                    )
                    .map_err(socket_error_to_syscall);
            }
            validate_user_ptr(buf, len)?;
            let mut data = try_admitted_zeroed_buffer(mm::HeapClass::SocketPayload, len)?;
            copy_from_user(&mut data, buf)?;
            return net::socket_table()
                .send_udp_v6_loopback_scoped(
                    &socket,
                    &ctx,
                    cap_id,
                    dst_ip6,
                    dst_port,
                    Some(dest6.sin6_scope_id),
                    &data,
                )
                .map_err(socket_error_to_syscall);
        }

        // Read destination address
        let dest = read_sockaddr_in(dest_addr, addrlen)?;
        if dest.sin_family != AF_INET as u16 {
            return Err(SyscallError::EAFNOSUPPORT);
        }
        let dst_port = dest.port();
        if dst_port == 0 {
            return Err(SyscallError::EINVAL);
        }
        let dst_ip = normalize_v4_dst_ip(net::Ipv4Addr(dest.ip_bytes()));

        if len == 0 {
            return send_udp_payload(&socket, &ctx, cap_id, dst_ip, dst_port, &[]);
        }

        validate_user_ptr(buf, len)?;
        const UDP_SEND_STACK_BUF: usize = 1536;
        if len <= UDP_SEND_STACK_BUF {
            let mut stack_raw = core::mem::MaybeUninit::<[u8; UDP_SEND_STACK_BUF]>::uninit();
            // SAFETY: `copy_from_user` writes all `len` bytes before returning `Ok(())`.
            // lint-repr-c-copy: allow (u8 byte staging buffer written by copy_from_user)
            let dst =
                unsafe { core::slice::from_raw_parts_mut(stack_raw.as_mut_ptr() as *mut u8, len) };
            copy_from_user(dst, buf)?;
            return send_udp_payload(&socket, &ctx, cap_id, dst_ip, dst_port, dst);
        }
        // Include the user-copy staging buffer in the socket-payload
        // ledger; PendingDatagram takes its own retained charge on publication.
        let mut data = try_admitted_zeroed_buffer(mm::HeapClass::SocketPayload, len)?;
        copy_from_user(&mut data, buf)?;
        send_udp_payload(&socket, &ctx, cap_id, dst_ip, dst_port, &data)
    })();
    if zerocopy_active {
        if let Ok(sent) = send_res {
            if sent > 0 {
                let _ = socket.record_zerocopy_send(true);
            }
        }
    }
    if matches!(send_res, Err(SyscallError::EPIPE)) && (flag_bits & MSG_NOSIGNAL) == 0 {
        if let Some(pid) = current_pid() {
            let _ = crate::signal::send_signal_kernel_thread(pid, crate::signal::Signal::SIGPIPE);
        }
    }
    send_res
}

/// Resolve the send timeout from nonblock/MSG_DONTWAIT and `SO_SNDTIMEO`.
#[inline]
pub(super) fn resolve_send_timeout(
    socket: &net::SocketState,
    nonblock: bool,
    flags: u32,
) -> (Option<u64>, bool) {
    if nonblock || (flags & MSG_DONTWAIT != 0) {
        return (Some(0), false);
    }
    let us = socket.sndtimeo_us();
    if us > 0 {
        (Some(us.saturating_mul(1000)), true)
    } else {
        (None, false)
    }
}

/// Shared TCP payload transmit core for `sys_sendto` and `sys_sendmsg`.
pub(super) fn send_tcp_payload(
    socket: &net::SocketArc,
    ctx: &lsm::ProcessCtx,
    cap_id: cap::CapId,
    data: &[u8],
    nonblock: bool,
    flags: u32,
) -> SyscallResult {
    if let Some(hooks) = net::bpf_net_hooks() {
        if hooks.has_active_cgroup_inet() {
            let family = if socket.domain == net::SocketDomain::Inet6 {
                10
            } else {
                2
            };
            if !hooks.run_cgroup_inet_egress(socket.cgroup_id, data, family, 6) {
                return Err(SyscallError::EPERM);
            }
        }
    }
    if is_native_v6_peer(socket) {
        return net::socket_table()
            .tcp_v6_send_loopback(socket, ctx, cap_id, data)
            .map_err(socket_error_to_syscall);
    }
    // Linux TCP_FASTOPEN_CONNECT: if `connect()` deferred the SYN on a cached TFO
    // cookie hit, atomically transition the reservation into an active open under
    // one socket-operation guard (preserving it on preparation failure).
    if let Some((_tfo_dst_ip, _tfo_dst_port, syn_result, tfo_sent)) = net::socket_table()
        .connect_from_deferred_fastopen(
            socket,
            ctx,
            cap_id,
            |dst_ip| net::select_source_ip(socket.local_ip(), dst_ip, socket.net_ns_id.0),
            data,
        )
        .map_err(socket_error_to_syscall)?
    {
        let eff_nonblock = nonblock || (flags & MSG_DONTWAIT) != 0;
        let tfo_sent =
            finish_tcp_v4_connect_tx_and_wait(socket, eff_nonblock, syn_result, tfo_sent)?;
        if tfo_sent >= data.len() || (tfo_sent > 0 && eff_nonblock) {
            return Ok(tfo_sent);
        }
        return match send_tcp_payload(socket, ctx, cap_id, &data[tfo_sent..], eff_nonblock, flags) {
            Ok(rem) => Ok(tfo_sent + rem),
            Err(_) if tfo_sent > 0 => Ok(tfo_sent),
            Err(e) => Err(e),
        };
    }
    // Capture the live connection generation BEFORE reading endpoint metadata so
    // a concurrent teardown + reconnect cannot pair stale addresses with a new
    // generation. A zero generation after deferred Fast Open handling means no
    // active connection exists.
    let initial_conn_gen = socket.active_tcp_conn_gen();
    if initial_conn_gen == 0 {
        return Err(SyscallError::ENOTCONN);
    }
    let remote_ip = socket
        .remote_ip()
        .map(net::Ipv4Addr)
        .ok_or(SyscallError::ENOTCONN)?;
    let local_ip = socket
        .local_ip()
        .map(net::Ipv4Addr)
        .filter(|ip| !ip.is_unspecified());
    if socket.active_tcp_conn_gen() != initial_conn_gen {
        return Err(SyscallError::ENOTCONN);
    }
    let ttl = socket.ip_ttl();

    let (send_timeout, has_sndtimeo) = resolve_send_timeout(socket, nonblock, flags);
    let deadline_ns = send_timeout
        .filter(|&ns| ns > 0)
        .map(|ns| crate::time::monotonic_ns().saturating_add(ns));

    let is_loopback = local_ip.is_some_and(|ip| ip.is_loopback()) && remote_ip.is_loopback();
    loop {
        let writable_wait = socket.tcp_writable_wait_snapshot();
        if socket.active_tcp_conn_gen() != initial_conn_gen {
            return Err(SyscallError::ENOTCONN);
        }
        if is_loopback && !data.is_empty() {
            match net::socket_table().tcp_send_loopback_fast_for_gen(
                socket,
                ctx,
                cap_id,
                data,
                initial_conn_gen,
            ) {
                Ok(Some(bytes_sent)) => return Ok(bytes_sent),
                Ok(None) => {}
                Err(net::SocketError::WouldBlock) => {
                    if send_timeout == Some(0) {
                        return Err(SyscallError::EAGAIN);
                    }
                    let remaining = match deadline_ns {
                        Some(dl) => {
                            let now = crate::time::monotonic_ns();
                            if now >= dl {
                                return Err(SyscallError::EAGAIN);
                            }
                            Some(dl - now)
                        }
                        None => None,
                    };
                    match socket.wait_tcp_writable_since(writable_wait, remaining) {
                        Ok(()) => continue,
                        Err(net::SocketError::WouldBlock) => {
                            return Err(if has_sndtimeo {
                                SyscallError::EAGAIN
                            } else {
                                SyscallError::EAGAIN
                            });
                        }
                        Err(e) => return Err(socket_error_to_syscall(e)),
                    }
                }
                Err(e) => return Err(socket_error_to_syscall(e)),
            }
        }
        let send_res = net::socket_table().tcp_send_paced_for_gen(
            socket,
            ctx,
            cap_id,
            data,
            ttl,
            initial_conn_gen,
        );
        match send_res {
            Ok(net::TcpSendOutcome::PacedEnqueued {
                bytes_sent,
                seg_count,
                now_ns,
            }) => {
                // Segments were atomically admitted and enqueued into `FQ_TX_QDISC`
                // under `sock.tcp`; drain ready EDT bursts now outside `sock.tcp`.
                let _ = net::drain_paced_tx_queue(now_ns, seg_count.max(16));
                return Ok(bytes_sent);
            }
            Ok(net::TcpSendOutcome::Direct {
                bytes_sent,
                segments,
                mss,
            }) => {
                // Ignore transmit failures — data is already committed
                // to the TCP send buffer with snd_nxt advanced. The retransmission
                // timer will re-send on failure.
                let gso_mss = if mss != 0 {
                    mss
                } else {
                    socket.tcp_maxseg().min(u32::from(u16::MAX)) as u16
                };
                let _ = net::transmit_tcp_batch_opts(
                    local_ip,
                    remote_ip,
                    segments.as_slice(),
                    gso_mss,
                    socket.net_ns_id.0,
                    ttl,
                );
                return Ok(bytes_sent);
            }
            Err(net::SocketError::WouldBlock) => {
                if send_timeout == Some(0) {
                    return Err(SyscallError::EAGAIN);
                }
                let remaining = match deadline_ns {
                    Some(dl) => {
                        let now = crate::time::monotonic_ns();
                        if now >= dl {
                            return Err(SyscallError::EAGAIN);
                        }
                        Some(dl - now)
                    }
                    None => None,
                };
                match socket.wait_tcp_writable_since(writable_wait, remaining) {
                    Ok(()) => continue,
                    Err(net::SocketError::WouldBlock) => {
                        return Err(if has_sndtimeo {
                            SyscallError::EAGAIN
                        } else {
                            SyscallError::EAGAIN
                        });
                    }
                    Err(e) => return Err(socket_error_to_syscall(e)),
                }
            }
            Err(e) => return Err(socket_error_to_syscall(e)),
        }
    }
}

/// Per-message send overrides parsed from INET/INET6 `sendmsg` `cmsghdr` entries.
#[derive(Clone, Copy, Debug, Default)]
struct InetSendCmsg {
    ip_src_override: Option<net::Ipv4Addr>,
    ip_ifindex_override: Option<u32>,
    ip_ttl_override: Option<u8>,
    ip_tos_override: Option<u8>,
    ipv6_src_override: Option<net::Ipv6Addr>,
    ipv6_mapped_v4_src_override: Option<net::Ipv4Addr>,
    ipv6_ifindex_override: Option<u32>,
    ipv6_hoplimit_override: Option<u8>,
    ipv6_tclass_override: Option<u8>,
    udp_gso_override: Option<u16>,
    has_ip_cmsg: bool,
    has_ipv6_native_cmsg: bool,
    has_ipv6_mapped_pktinfo: bool,
    has_udp_cmsg: bool,
}

impl InetSendCmsg {
    /// Translate an `AF_INET6` cmsg set for a dual-stack IPv4-mapped destination,
    /// carrying `IPV6_PKTINFO` mapped IPv4 source and interface index into the IPv4 path.
    fn translate_for_v4_mapped(&self) -> Result<Self, SyscallError> {
        if self.has_ipv6_native_cmsg {
            return Err(SyscallError::EINVAL);
        }
        let mut translated = *self;
        if let Some(mapped_src) = self.ipv6_mapped_v4_src_override {
            if let Some(explicit_v4) = translated.ip_src_override {
                if explicit_v4 != mapped_src {
                    return Err(SyscallError::EINVAL);
                }
            } else {
                translated.ip_src_override = Some(mapped_src);
            }
        }
        if let Some(ifidx) = self.ipv6_ifindex_override {
            if let Some(explicit_if) = translated.ip_ifindex_override {
                if explicit_if != ifidx {
                    return Err(SyscallError::EINVAL);
                }
            } else {
                translated.ip_ifindex_override = Some(ifidx);
            }
        }
        Ok(translated)
    }
}

const INET_CMSG_HDR_LEN: usize = core::mem::size_of::<CMsgHdr>(); // 16 bytes
const MAX_INET_CMSG_BYTES: usize = 4096;

#[inline]
const fn inet_cmsg_align(len: usize) -> Option<usize> {
    match len.checked_add(7) {
        Some(v) => Some(v & !7),
        None => None,
    }
}

/// Parse INET/INET6 `sendmsg` ancillary control messages from `hdr.msg_control`.
fn parse_inet_send_cmsgs(
    socket: &net::SocketState,
    is_udp: bool,
    ctrl_ptr: *const u8,
    ctrl_len: usize,
) -> Result<InetSendCmsg, SyscallError> {
    if ctrl_len == 0 {
        return Ok(InetSendCmsg::default());
    }
    if ctrl_len > MAX_INET_CMSG_BYTES {
        return Err(SyscallError::ENOBUFS);
    }
    if ctrl_ptr.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr(ctrl_ptr, ctrl_len)?;

    if ctrl_len <= 256 {
        let mut stack_buf = [0u8; 256];
        copy_from_user(&mut stack_buf[..ctrl_len], ctrl_ptr)?;
        parse_inet_send_cmsgs_slice(
            socket.domain,
            socket.net_ns_id,
            is_udp,
            &stack_buf[..ctrl_len],
        )
    } else {
        let mut heap_buf = mm::AdmittedVec::try_zeroed(mm::HeapClass::SocketPayload, ctrl_len)
            .map_err(|_| SyscallError::ENOMEM)?;
        copy_from_user(heap_buf.as_mut_slice(), ctrl_ptr)?;
        parse_inet_send_cmsgs_slice(socket.domain, socket.net_ns_id, is_udp, heap_buf.as_slice())
    }
}

fn parse_inet_send_cmsgs_slice(
    domain: net::SocketDomain,
    net_ns_id: cap::NamespaceId,
    is_udp: bool,
    ctrl_slice: &[u8],
) -> Result<InetSendCmsg, SyscallError> {
    let mut parsed = InetSendCmsg::default();
    let ns_id = net_ns_id.0;
    let mut offset = 0usize;
    while offset < ctrl_slice.len() {
        let rem = ctrl_slice.len() - offset;
        if rem < INET_CMSG_HDR_LEN {
            return Err(SyscallError::EINVAL);
        }
        let hdr_bytes = &ctrl_slice[offset..offset + INET_CMSG_HDR_LEN];
        let cmsg_len = usize::from_ne_bytes([
            hdr_bytes[0],
            hdr_bytes[1],
            hdr_bytes[2],
            hdr_bytes[3],
            hdr_bytes[4],
            hdr_bytes[5],
            hdr_bytes[6],
            hdr_bytes[7],
        ]);
        let cmsg_level =
            i32::from_ne_bytes([hdr_bytes[8], hdr_bytes[9], hdr_bytes[10], hdr_bytes[11]]);
        let cmsg_type =
            i32::from_ne_bytes([hdr_bytes[12], hdr_bytes[13], hdr_bytes[14], hdr_bytes[15]]);

        if cmsg_len < INET_CMSG_HDR_LEN || cmsg_len > rem {
            return Err(SyscallError::EINVAL);
        }
        let data = &ctrl_slice[offset + INET_CMSG_HDR_LEN..offset + cmsg_len];

        match (cmsg_level, cmsg_type) {
            (IPPROTO_IP, IP_PKTINFO) => {
                if !is_udp {
                    return Err(SyscallError::EINVAL);
                }
                if data.len() != 12 {
                    return Err(SyscallError::EINVAL);
                }
                let ifindex = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
                let spec_dst = net::Ipv4Addr([data[4], data[5], data[6], data[7]]);
                if ifindex < 0 {
                    return Err(SyscallError::EINVAL);
                }
                if ifindex > 0 {
                    let _ = resolve_ifindex_primary_ip_in_ns(ns_id, ifindex as u32)?;
                    parsed.ip_ifindex_override = Some(ifindex as u32);
                }
                if !spec_dst.is_unspecified() {
                    if resolve_local_ip_ifindex_in_ns(ns_id, spec_dst).is_none() {
                        return Err(SyscallError::EADDRNOTAVAIL);
                    }
                    parsed.ip_src_override = Some(spec_dst);
                }
                parsed.has_ip_cmsg = true;
            }
            (IPPROTO_IP, IP_TTL) => {
                if !is_udp || data.len() != 4 {
                    return Err(SyscallError::EINVAL);
                }
                let ttl = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
                if !(1..=255).contains(&ttl) {
                    return Err(SyscallError::EINVAL);
                }
                parsed.ip_ttl_override = Some(ttl as u8);
                parsed.has_ip_cmsg = true;
            }
            (IPPROTO_IP, IP_TOS) => {
                if !is_udp {
                    return Err(SyscallError::EINVAL);
                }
                let tos = if data.len() == 1 {
                    data[0]
                } else if data.len() == 4 {
                    let val = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
                    if !(0..=255).contains(&val) {
                        return Err(SyscallError::EINVAL);
                    }
                    val as u8
                } else {
                    return Err(SyscallError::EINVAL);
                };
                parsed.ip_tos_override = Some(tos);
                parsed.has_ip_cmsg = true;
            }
            (IPPROTO_IPV6, IPV6_PKTINFO) => {
                if !is_udp || domain != net::SocketDomain::Inet6 || data.len() != 20 {
                    return Err(SyscallError::EINVAL);
                }
                let mut addr_bytes = [0u8; 16];
                addr_bytes.copy_from_slice(&data[0..16]);
                let src6 = net::Ipv6Addr(addr_bytes);
                let ifindex = u32::from_ne_bytes([data[16], data[17], data[18], data[19]]);
                if ifindex != 0 && !net::socket_table().is_known_ipv6_ifindex_in_ns(ns_id, ifindex)
                {
                    return Err(SyscallError::ENODEV);
                }
                if let Some(v4_src) = src6.to_ipv4_mapped() {
                    if resolve_local_ip_ifindex_in_ns(ns_id, v4_src).is_none() {
                        return Err(SyscallError::EADDRNOTAVAIL);
                    }
                    parsed.ipv6_mapped_v4_src_override = Some(v4_src);
                    parsed.has_ipv6_mapped_pktinfo = true;
                } else if !src6.is_unspecified() {
                    if src6.is_multicast() {
                        return Err(SyscallError::EADDRNOTAVAIL);
                    }
                    if src6.is_link_local() {
                        if ifindex != 0
                            && net::resolve_ipv6_link_local_for_if(ns_id, ifindex) != Some(src6)
                        {
                            return Err(SyscallError::EADDRNOTAVAIL);
                        }
                    } else if !net::socket_table().is_bindable_ipv6_addr(net_ns_id, src6) {
                        return Err(SyscallError::EADDRNOTAVAIL);
                    }
                    parsed.ipv6_src_override = Some(src6);
                    parsed.has_ipv6_native_cmsg = true;
                }
                if ifindex != 0 {
                    parsed.ipv6_ifindex_override = Some(ifindex);
                }
            }
            (IPPROTO_IPV6, IPV6_HOPLIMIT) => {
                if !is_udp || domain != net::SocketDomain::Inet6 || data.len() != 4 {
                    return Err(SyscallError::EINVAL);
                }
                let hops = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
                if hops == -1 {
                    parsed.ipv6_hoplimit_override = None;
                } else if (0..=255).contains(&hops) {
                    parsed.ipv6_hoplimit_override = Some(hops as u8);
                } else {
                    return Err(SyscallError::EINVAL);
                }
                parsed.has_ipv6_native_cmsg = true;
            }
            (IPPROTO_IPV6, IPV6_TCLASS) => {
                if !is_udp || domain != net::SocketDomain::Inet6 || data.len() != 4 {
                    return Err(SyscallError::EINVAL);
                }
                let tc = i32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
                if tc == -1 {
                    parsed.ipv6_tclass_override = Some(0);
                } else if (0..=255).contains(&tc) {
                    parsed.ipv6_tclass_override = Some(tc as u8);
                } else {
                    return Err(SyscallError::EINVAL);
                }
                parsed.has_ipv6_native_cmsg = true;
            }
            (SOL_UDP, UDP_SEGMENT) => {
                if !is_udp || data.len() != 2 {
                    return Err(SyscallError::EINVAL);
                }
                let seg = u16::from_ne_bytes([data[0], data[1]]);
                parsed.udp_gso_override = Some(seg);
                parsed.has_udp_cmsg = true;
            }
            _ => return Err(SyscallError::EINVAL),
        }

        let Some(step) = inet_cmsg_align(cmsg_len) else {
            return Err(SyscallError::EINVAL);
        };
        let Some(next) = offset.checked_add(step) else {
            return Err(SyscallError::EINVAL);
        };
        offset = next;
    }

    Ok(parsed)
}

/// Append one `cmsghdr + payload` entry into `out` following Linux `put_cmsg` rules.
///
/// - If remaining capacity `rem < INET_CMSG_HDR_LEN` (16 bytes), sets `*ctrunc = true`
///   without writing a header.
/// - If `INET_CMSG_HDR_LEN <= rem < cmsg_len`, writes a truncated `rem`-byte entry
///   (`cmsg_len = rem`, payload clipped to `rem - 16`), sets `*ctrunc = true`, and
///   consumes all remaining capacity so no subsequent smaller cmsg replaces it.
/// - Otherwise writes `min(align8(cmsg_len), rem)` bytes without `MSG_CTRUNC`.
fn put_inet_cmsg(
    out: &mut [u8; 256],
    cap: usize,
    written: &mut usize,
    ctrunc: &mut bool,
    level: i32,
    ty: i32,
    payload: &[u8],
) {
    let cmsg_len = INET_CMSG_HDR_LEN + payload.len();
    let cmsg_space = inet_cmsg_align(cmsg_len).unwrap_or(cmsg_len);
    let rem = cap.saturating_sub(*written);
    if rem < INET_CMSG_HDR_LEN {
        *ctrunc = true;
        return;
    }
    let start = *written;
    if rem < cmsg_len {
        *ctrunc = true;
        let copy_payload = rem - INET_CMSG_HDR_LEN;
        debug_assert!(start + rem <= out.len());
        out[start..start + 8].copy_from_slice(&rem.to_ne_bytes());
        out[start + 8..start + 12].copy_from_slice(&level.to_ne_bytes());
        out[start + 12..start + 16].copy_from_slice(&ty.to_ne_bytes());
        if copy_payload > 0 {
            out[start + 16..start + 16 + copy_payload].copy_from_slice(&payload[..copy_payload]);
        }
        *written = start + rem;
        return;
    }
    let step = cmsg_space.min(rem);
    debug_assert!(start + step <= out.len());
    out[start..start + 8].copy_from_slice(&cmsg_len.to_ne_bytes());
    out[start + 8..start + 12].copy_from_slice(&level.to_ne_bytes());
    out[start + 12..start + 16].copy_from_slice(&ty.to_ne_bytes());
    out[start + 16..start + 16 + payload.len()].copy_from_slice(payload);
    // Remaining trailing alignment bytes inside `out` are already zeroed.
    *written = start + step;
}

/// Encode enabled INET/INET6 receive ancillary messages for a UDP datagram (or TCP timestamp)
/// and copy them into the caller's `msg_control` buffer.
///
/// Returns `(bytes_written, ctrunc)` so the caller can update `msghdr.msg_controllen`
/// and OR `MSG_CTRUNC` into `msghdr.msg_flags`.
fn write_inet_recv_cmsgs(
    socket: &net::SocketState,
    pkt: Option<&net::PendingDatagram>,
    tcp_rx_realtime_ns: Option<u64>,
    control_out: Option<(*mut u8, usize)>,
) -> Result<(usize, bool), SyscallError> {
    let ts_mode = socket.timestamp_mode();
    let emit_ts_ns = ts_mode == 2;
    let emit_ts_us = ts_mode == 1;
    let emit_ip_pktinfo = pkt.is_some() && socket.ip_pktinfo();
    let emit_ip_ttl = pkt.is_some() && socket.ip_recvttl();
    let emit_ip_tos = pkt.is_some() && socket.ip_recvtos();
    let is_v6_sock = socket.domain == net::SocketDomain::Inet6;
    let pkt_is_native_v6 = pkt.is_some_and(|p| p.src_ip6.is_some());
    // Linux net/ipv6/udp.c: IPV6_PKTINFO is emitted for both native IPv6 and
    // dual-stack IPv4-mapped datagrams, while IPV6_HOPLIMIT and IPV6_TCLASS are
    // emitted only for native IPv6 datagrams.
    let emit_v6_pktinfo = pkt.is_some() && is_v6_sock && socket.ipv6_recvpktinfo();
    let emit_v6_hoplimit = pkt_is_native_v6 && is_v6_sock && socket.ipv6_recvhoplimit();
    let emit_v6_tclass = pkt_is_native_v6 && is_v6_sock && socket.ipv6_recvtclass();

    let any_v4 = !pkt_is_native_v6 && (emit_ip_pktinfo || emit_ip_ttl || emit_ip_tos);
    let any_v6 = emit_v6_pktinfo || emit_v6_hoplimit || emit_v6_tclass;
    let any_cmsg = emit_ts_ns || emit_ts_us || any_v4 || any_v6;

    if !any_cmsg {
        return Ok((0, false));
    }

    let (ctrl_ptr, ctrl_cap) = match control_out {
        Some((ptr, cap)) if cap > 0 => {
            if ptr.is_null() {
                return Err(SyscallError::EFAULT);
            }
            (ptr, cap)
        }
        _ => return Ok((0, true)),
    };

    let mut out = [0u8; 256];
    let eff_cap = ctrl_cap.min(out.len());
    let mut written = 0usize;
    let mut ctrunc = false;

    if emit_ts_ns || emit_ts_us {
        let ns = pkt
            .map(|p| p.rx_realtime_ns)
            .or(tcp_rx_realtime_ns)
            .unwrap_or(0);
        let tv_sec = (ns / 1_000_000_000) as i64;
        let sub = if emit_ts_ns {
            (ns % 1_000_000_000) as i64
        } else {
            ((ns % 1_000_000_000) / 1_000) as i64
        };
        let mut ts_buf = [0u8; 16];
        ts_buf[0..8].copy_from_slice(&tv_sec.to_ne_bytes());
        ts_buf[8..16].copy_from_slice(&sub.to_ne_bytes());
        let ty = if emit_ts_ns {
            SO_TIMESTAMPNS
        } else {
            SO_TIMESTAMP
        };
        put_inet_cmsg(
            &mut out,
            eff_cap,
            &mut written,
            &mut ctrunc,
            SOL_SOCKET,
            ty,
            &ts_buf,
        );
    }

    if let Some(dgram) = pkt {
        let ns_id = socket.net_ns_id.0;
        // Linux net/ipv6/udp.c: on dual-stack sockets, mapped IPV6_PKTINFO is
        // emitted after SO_TIMESTAMP* and BEFORE IPv4 ancillary controls so the
        // IPv6 entry survives tight control-buffer truncation (MSG_CTRUNC).
        if any_v6 {
            let dst_v6 = dgram
                .dst_ip6
                .unwrap_or_else(|| net::Ipv6Addr::from_ipv4_mapped(dgram.dst_ip).0);
            if emit_v6_pktinfo {
                let ifindex = if dgram.rx_ifindex != 0 {
                    dgram.rx_ifindex
                } else {
                    net::IFINDEX_LO
                };
                let mut pktinfo6 = [0u8; 20];
                pktinfo6[0..16].copy_from_slice(&dst_v6);
                pktinfo6[16..20].copy_from_slice(&ifindex.to_ne_bytes());
                put_inet_cmsg(
                    &mut out,
                    eff_cap,
                    &mut written,
                    &mut ctrunc,
                    IPPROTO_IPV6,
                    IPV6_PKTINFO,
                    &pktinfo6,
                );
            }
            if emit_v6_hoplimit {
                let hops_i32 = i32::from(dgram.ttl);
                put_inet_cmsg(
                    &mut out,
                    eff_cap,
                    &mut written,
                    &mut ctrunc,
                    IPPROTO_IPV6,
                    IPV6_HOPLIMIT,
                    &hops_i32.to_ne_bytes(),
                );
            }
            if emit_v6_tclass {
                let tc_i32 = i32::from(dgram.tos);
                put_inet_cmsg(
                    &mut out,
                    eff_cap,
                    &mut written,
                    &mut ctrunc,
                    IPPROTO_IPV6,
                    IPV6_TCLASS,
                    &tc_i32.to_ne_bytes(),
                );
            }
        }
        if any_v4 {
            let dst_v4 = if !dgram.dst_ip.is_unspecified() {
                dgram.dst_ip
            } else {
                socket
                    .local_ip()
                    .map(net::Ipv4Addr)
                    .unwrap_or(net::Ipv4Addr::LOCALHOST)
            };
            if emit_ip_pktinfo {
                let ifindex = if dgram.rx_ifindex != 0 {
                    dgram.rx_ifindex
                } else {
                    resolve_local_ip_ifindex_in_ns(ns_id, dst_v4).unwrap_or(net::IFINDEX_LO)
                };
                let spec_dst = if dst_v4.is_multicast() || dst_v4.is_broadcast() {
                    resolve_ifindex_primary_ip_in_ns(ns_id, ifindex).unwrap_or(dst_v4)
                } else {
                    dst_v4
                };
                let mut pktinfo = [0u8; 12];
                pktinfo[0..4].copy_from_slice(&(ifindex as i32).to_ne_bytes());
                pktinfo[4..8].copy_from_slice(&spec_dst.0);
                pktinfo[8..12].copy_from_slice(&dst_v4.0);
                put_inet_cmsg(
                    &mut out,
                    eff_cap,
                    &mut written,
                    &mut ctrunc,
                    IPPROTO_IP,
                    IP_PKTINFO,
                    &pktinfo,
                );
            }
            if emit_ip_ttl {
                let ttl_i32 = i32::from(dgram.ttl);
                put_inet_cmsg(
                    &mut out,
                    eff_cap,
                    &mut written,
                    &mut ctrunc,
                    IPPROTO_IP,
                    IP_TTL,
                    &ttl_i32.to_ne_bytes(),
                );
            }
            if emit_ip_tos {
                let tos_b = [dgram.tos];
                put_inet_cmsg(
                    &mut out,
                    eff_cap,
                    &mut written,
                    &mut ctrunc,
                    IPPROTO_IP,
                    IP_TOS,
                    &tos_b,
                );
            }
        }
    }

    if written > 0 {
        validate_user_ptr_mut(ctrl_ptr, written)?;
        copy_to_user(ctrl_ptr, &out[..written])?;
    }
    Ok((written, ctrunc))
}

/// Shared UDP payload transmit core for `sys_sendto` and `sys_sendmsg`.
pub(super) fn send_udp_payload(
    socket: &net::SocketArc,
    ctx: &lsm::ProcessCtx,
    cap_id: cap::CapId,
    dst_ip: net::Ipv4Addr,
    dst_port: u16,
    data: &[u8],
) -> SyscallResult {
    send_udp_payload_with_cmsg(socket, ctx, cap_id, dst_ip, dst_port, data, None)
}

/// UDPv4 transmit core honoring optional per-message `sendmsg` cmsg overrides.
fn send_udp_payload_with_cmsg(
    socket: &net::SocketArc,
    ctx: &lsm::ProcessCtx,
    cap_id: cap::CapId,
    dst_ip: net::Ipv4Addr,
    dst_port: u16,
    data: &[u8],
    cmsg: Option<&InetSendCmsg>,
) -> SyscallResult {
    if let Some(hooks) = net::bpf_net_hooks() {
        if hooks.has_active_cgroup_inet() {
            let family = if socket.domain == net::SocketDomain::Inet6 {
                10
            } else {
                2
            };
            if !hooks.run_cgroup_inet_egress(socket.cgroup_id, data, family, 17) {
                return Err(SyscallError::EPERM);
            }
        }
    }
    let src_override = cmsg.and_then(|c| c.ip_src_override);
    let ifindex_override = cmsg.and_then(|c| c.ip_ifindex_override);
    let has_per_msg_src = src_override.is_some() || ifindex_override.is_some();
    let src_ip = if has_per_msg_src {
        net::resolve_ipv4_udp_egress_src(
            socket.net_ns_id.0,
            socket.local_ip(),
            dst_ip,
            src_override,
            ifindex_override,
        )
        .map_err(tx_error_to_syscall)?
    } else {
        net::select_source_ip(socket.local_ip(), dst_ip, socket.net_ns_id.0)
    };
    // Auto-bind only the port. The route or cmsg source belongs to this
    // datagram and must not constrain later sends or incoming replies.
    let bind_ip = net::Ipv4Addr::UNSPECIFIED;
    let eff_ttl = cmsg
        .and_then(|c| c.ip_ttl_override)
        .unwrap_or_else(|| socket.ip_ttl());
    let eff_mcast_ttl = cmsg
        .and_then(|c| c.ip_ttl_override)
        .unwrap_or_else(|| socket.multicast_ttl());
    let eff_tos = cmsg
        .and_then(|c| c.ip_tos_override)
        .unwrap_or_else(|| socket.ip_tos());
    let udp_gso_size = cmsg
        .and_then(|c| c.udp_gso_override)
        .unwrap_or_else(|| socket.udp_gso_size());

    if dst_ip.is_loopback() && ifindex_override.is_none_or(|i| i == net::IFINDEX_LO) {
        if let Some(sent) = net::socket_table()
            .send_udp_v4_loopback_fast_opts(
                socket,
                ctx,
                cap_id,
                src_ip,
                dst_ip,
                dst_port,
                eff_ttl,
                eff_tos,
                udp_gso_size,
                data,
            )
            .map_err(|err| match err {
                net::LoopbackUdpFastError::Socket(e) => socket_error_to_syscall(e),
                net::LoopbackUdpFastError::Tx(e) => tx_error_to_syscall(e),
            })?
        {
            return Ok(sent);
        }
    }
    if udp_gso_size > 0 && data.len().div_ceil(usize::from(udp_gso_size)) > net::UDP_GSO_MAX_SEGS {
        return Err(SyscallError::EINVAL);
    }

    if dst_ip.is_multicast() {
        let mcast_if = socket.multicast_if();
        // Keep the multicast egress interface independent of `ipi_spec_dst`:
        // Linux retains `IP_MULTICAST_IF` whenever `IP_PKTINFO` leaves `ipi_ifindex == 0`.
        let mcast_if_override = if ifindex_override.is_some() {
            ifindex_override
        } else if !mcast_if.is_unspecified() {
            resolve_local_ip_ifindex_in_ns(socket.net_ns_id.0, mcast_if)
        } else {
            None
        };
        let mcast_src = if let Some(s) = src_override {
            s
        } else if ifindex_override.is_some() {
            src_ip
        } else if !mcast_if.is_unspecified() {
            mcast_if
        } else {
            src_ip
        };
        if udp_gso_size > 0 && data.len() > usize::from(udp_gso_size) {
            for chunk in data.chunks(usize::from(udp_gso_size)) {
                let datagram = net::socket_table()
                    .send_to_udp_with_bind_ip(
                        socket, ctx, cap_id, bind_ip, mcast_src, dst_ip, dst_port, chunk,
                    )
                    .map_err(socket_error_to_syscall)?;
                net::transmit_udp_multicast_tos_opts_if(
                    (!mcast_src.is_unspecified()).then_some(mcast_src),
                    dst_ip,
                    &datagram,
                    socket.net_ns_id.0,
                    eff_mcast_ttl,
                    eff_tos,
                    socket.multicast_loop(),
                    mcast_if_override,
                )
                .map_err(tx_error_to_syscall)?;
                net::socket_table().commit_udp_send(socket, chunk.len());
            }
            return Ok(data.len());
        }
        let datagram = net::socket_table()
            .send_to_udp_with_bind_ip(
                socket, ctx, cap_id, bind_ip, mcast_src, dst_ip, dst_port, data,
            )
            .map_err(socket_error_to_syscall)?;
        net::transmit_udp_multicast_tos_opts_if(
            (!mcast_src.is_unspecified()).then_some(mcast_src),
            dst_ip,
            &datagram,
            socket.net_ns_id.0,
            eff_mcast_ttl,
            eff_tos,
            socket.multicast_loop(),
            mcast_if_override,
        )
        .map_err(tx_error_to_syscall)?;
        net::socket_table().commit_udp_send(socket, data.len());
        return Ok(data.len());
    }

    let datagram = net::socket_table()
        .send_to_udp_with_bind_ip(socket, ctx, cap_id, bind_ip, src_ip, dst_ip, dst_port, data)
        .map_err(socket_error_to_syscall)?;

    if udp_gso_size > 0 {
        net::transmit_udp_datagram_gso_tos_opts_if(
            (!src_ip.is_unspecified()).then_some(src_ip),
            dst_ip,
            &datagram,
            udp_gso_size,
            socket.net_ns_id.0,
            eff_ttl,
            eff_tos,
            ifindex_override,
        )
        .map_err(tx_error_to_syscall)?;
    } else {
        net::transmit_udp_datagram_tos_opts_if(
            (!src_ip.is_unspecified()).then_some(src_ip),
            dst_ip,
            &datagram,
            socket.net_ns_id.0,
            eff_ttl,
            eff_tos,
            ifindex_override,
        )
        .map_err(tx_error_to_syscall)?;
    }
    net::socket_table().commit_udp_send(socket, data.len());

    Ok(data.len())
}

/// Resolve the receive timeout from nonblock/MSG_DONTWAIT and `SO_RCVTIMEO`.
#[inline]
pub(super) fn resolve_recv_timeout(
    socket: &net::SocketState,
    nonblock: bool,
    flags: u32,
) -> (Option<u64>, bool) {
    if nonblock || (flags & MSG_DONTWAIT != 0) {
        return (Some(0), false);
    }
    let us = socket.rcvtimeo_us();
    if us > 0 {
        (Some(us.saturating_mul(1000)), true)
    } else {
        (None, false)
    }
}

/// sys_recvfrom - Receive data from socket (syscall 45).
///
/// Supports both UDP (connectionless) and TCP (connection-oriented) sockets.
/// For TCP: use with NULL src_addr for recv() semantics.
/// For UDP: use with non-NULL src_addr to get sender info.
///
/// # Arguments
/// * `fd` - Socket file descriptor
/// * `buf` - Buffer for received data
/// * `len` - Buffer length
/// * `flags` - Receive flags (MSG_DONTWAIT supported)
/// * `src_addr` - Buffer for source address (optional, NULL for TCP recv)
/// * `addrlen` - Pointer to address length (in/out)
///
/// # Security
/// - Verifies CapRights::READ
/// - Invokes LSM hook_net_recv for policy check
pub(super) fn sys_recvfrom(
    fd: i32,
    buf: *mut u8,
    len: usize,
    flags: i32,
    src_addr: *mut SockAddrIn,
    addrlen: *mut u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    let resolved = match resolve_socket_fd_unified(fd, entry_proc, false)? {
        SocketFdLookup::NotFound => return Err(SyscallError::EBADF),
        SocketFdLookup::NotSocket => return Err(SyscallError::ENOTSOCK),
        SocketFdLookup::Resolved(r) => r,
    };
    sys_recvfrom_resolved(resolved, buf, len, flags, src_addr, addrlen)
}

/// Non-blocking recvfrom variant against a retained `FileDescriptor` used by
/// `io_uring` `IORING_RECV_MULTISHOT` in the owning process context (direct copy
/// to user memory, zero bounce allocation).
pub(super) fn sys_recvfrom_file_nonblock(
    fd_obj: &FileDescriptor,
    fallback_cap: Option<&cap::CapEntry>,
    buf: *mut u8,
    len: usize,
    flags: i32,
) -> SyscallResult {
    let nonblock_flags = flags | (MSG_DONTWAIT as i32);
    let mut resolved = match resolve_socket_fd_unified_inner(
        SocketFdSource::ByFile(fd_obj),
        fallback_cap,
        None,
        false,
    )? {
        SocketFdLookup::NotFound => return Err(SyscallError::EBADF),
        SocketFdLookup::NotSocket => return Err(SyscallError::ENOTSOCK),
        SocketFdLookup::Resolved(r) => r,
    };
    if let ResolvedSocketFd::Vsock(ref mut vsock) = resolved {
        vsock.nonblock = true;
    }
    sys_recvfrom_resolved(
        resolved,
        buf,
        len,
        nonblock_flags,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    )
}

/// Non-blocking transactional recvfrom variant against a retained `FileDescriptor`
/// and explicit owning `ProcessArc` that invokes `write_out(chunk)` strictly
/// outside all socket spinlocks and commits socket consumption ONLY after
/// `write_out` succeeds. Used by background `io-ctrl` / `SQPOLL` workers so
/// remote-VM `EFAULT` never discards a datagram or advances a stream.
pub(super) fn sys_recvfrom_file_nonblock_with_commit<F>(
    target_proc: &ProcessArc,
    fd_obj: &FileDescriptor,
    fallback_cap: Option<&cap::CapEntry>,
    len: usize,
    flags: i32,
    mut write_out: F,
) -> SyscallResult
where
    F: FnMut(&[u8]) -> Result<(), SyscallError>,
{
    let flag_bits = (flags as u32) | MSG_DONTWAIT;
    let is_trunc = (flag_bits & MSG_TRUNC) != 0;

    let resolved = match resolve_socket_fd_unified_inner(
        SocketFdSource::ByFile(fd_obj),
        fallback_cap,
        Some(target_proc),
        false,
    )? {
        SocketFdLookup::NotFound => return Err(SyscallError::EBADF),
        SocketFdLookup::NotSocket => return Err(SyscallError::ENOTSOCK),
        SocketFdLookup::Resolved(r) => r,
    };

    match resolved {
        ResolvedSocketFd::Vsock(mut vsock) => {
            vsock.nonblock = true;
            super::vsock_sock::sys_vsock_recv_with_commit(
                &vsock,
                len,
                flag_bits & !MSG_TRUNC,
                &mut write_out,
            )
        }
        ResolvedSocketFd::Inet {
            cap_id,
            entry,
            socket,
            ctx,
            ..
        } => {
            if !entry.rights.allows(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            if (flag_bits & !(MSG_DONTWAIT | MSG_TRUNC)) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let map_recv_err = |error: net::RecvTransactionError<SyscallError>| match error {
                net::RecvTransactionError::Socket(error) => socket_error_to_syscall(error),
                net::RecvTransactionError::Commit(error) => error,
            };
            if socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp {
                net::socket_table()
                    .tcp_recv_nonblock_unlocked_commit(&socket, &ctx, cap_id, len, |data| {
                        if !data.is_empty() {
                            write_out(data)?;
                        }
                        Ok(())
                    })
                    .map_err(map_recv_err)
            } else if socket.ty == net::SocketType::Dgram
                && socket.proto == net::SocketProtocol::Udp
            {
                net::socket_table()
                    .recv_from_udp_nonblock_unlocked_commit(
                        &socket,
                        &ctx,
                        cap_id,
                        len,
                        |prefix, orig_len| {
                            if !prefix.is_empty() {
                                write_out(prefix)?;
                            }
                            Ok(if is_trunc { orig_len } else { prefix.len() })
                        },
                    )
                    .map_err(map_recv_err)
            } else {
                Err(SyscallError::EOPNOTSUPP)
            }
        }
        ResolvedSocketFd::Unix {
            cap_id,
            entry,
            sock,
            ctx,
            ..
        } => {
            if !entry.rights.allows(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            let lsm_ctx = sock.lsm_ctx(Some(cap_id));
            lsm::hook_net_recv(&ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;
            let staged = crate::unix_socket::begin_unix_recv(&sock, len, false, Some(0))?;
            let data = staged.chunk().data.as_slice();
            let copy_res = if !data.is_empty() {
                write_out(data)
            } else {
                Ok(())
            };
            match copy_res {
                Ok(()) => {
                    let ret_len = if is_trunc && sock.ty.preserves_boundaries() {
                        staged.chunk().orig_len
                    } else {
                        data.len()
                    };
                    crate::unix_socket::commit_unix_recv(&sock, staged);
                    Ok(ret_len)
                }
                Err(e) => {
                    crate::unix_socket::rollback_unix_recv(&sock, staged);
                    Err(e)
                }
            }
        }
        ResolvedSocketFd::Netlink {
            cap_id,
            entry,
            sock,
            ctx,
            ..
        } => {
            if !entry.rights.allows(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            let lsm_ctx = sock.lsm_ctx(Some(cap_id));
            lsm::hook_net_recv(&ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;
            netlink_recv_with_commit_blocking(&sock, false, true, |msg, _| {
                let full_len = msg.len();
                let n = core::cmp::min(len, full_len);
                if n > 0 {
                    write_out(&msg[..n])?;
                }
                Ok(if is_trunc { full_len } else { n })
            })
        }
        ResolvedSocketFd::Packet {
            cap_id,
            entry,
            sock,
            ctx,
            ..
        } => {
            if !entry.rights.allows(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            let lsm_ctx = sock.lsm_ctx(Some(cap_id));
            lsm::hook_net_recv(&ctx, &lsm_ctx, len).map_err(lsm_error_to_syscall)?;
            let copy_cap = len.min(net::packet_sock::MAX_PACKET_FRAME_BYTES);
            let mut kbuf = if copy_cap > 0 {
                mm::AdmittedVec::<u8>::try_zeroed(mm::HeapClass::SocketPayload, copy_cap)
                    .map_err(|_| SyscallError::ENOMEM)?
            } else {
                mm::AdmittedVec::new(mm::HeapClass::SocketPayload)
            };
            packet_recv_with_commit_blocking(
                &sock,
                kbuf.as_mut_slice(),
                false,
                true,
                |slice, orig_len, _| {
                    if !slice.is_empty() {
                        write_out(slice)?;
                    }
                    Ok(if is_trunc { orig_len } else { slice.len() })
                },
            )
        }
    }
}

#[inline(never)]
pub(super) fn sys_recvfrom_resolved(
    resolved: ResolvedSocketFd,
    buf: *mut u8,
    len: usize,
    flags: i32,
    src_addr: *mut SockAddrIn,
    addrlen: *mut u32,
) -> SyscallResult {
    let flag_bits = flags as u32;
    let (cap_id, entry, socket, nonblock, ctx) = match resolved {
        ResolvedSocketFd::Vsock(vsock) => {
            return super::vsock_sock::sys_vsock_recvfrom(&vsock, buf, len, flag_bits);
        }
        ResolvedSocketFd::Unix {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx,
            cred: _,
        } => {
            return sys_unix_recvfrom_resolved(
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                buf,
                len,
                flag_bits,
                src_addr as *mut u8,
                addrlen,
            );
        }
        ResolvedSocketFd::Netlink {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx: _,
        } => {
            return sys_netlink_recvfrom(
                cap_id,
                entry,
                sock,
                nonblock,
                buf,
                len,
                flag_bits,
                src_addr as *mut u8,
                addrlen,
            );
        }
        ResolvedSocketFd::Packet {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx: _,
        } => {
            if !entry.rights.allows(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            return sys_packet_recvfrom(
                cap_id,
                sock,
                nonblock,
                buf,
                len,
                flag_bits,
                src_addr as *mut u8,
                addrlen,
            );
        }
        ResolvedSocketFd::Inet {
            cap_id,
            entry,
            socket,
            nonblock,
            ctx,
        } => (cap_id, entry, socket, nonblock, ctx),
    };
    // Check READ right
    if !entry.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }

    // Determine socket type
    let is_tcp = socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp;
    let is_udp = socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp;
    if !is_tcp && !is_udp {
        return Err(SyscallError::EOPNOTSUPP);
    }
    let allowed_flags = if is_udp {
        MSG_DONTWAIT | MSG_PEEK | MSG_TRUNC
    } else {
        MSG_DONTWAIT | MSG_PEEK
    };
    if flag_bits & !allowed_flags != 0 {
        return Err(SyscallError::EINVAL);
    }
    let is_peek = (flag_bits & MSG_PEEK) != 0;
    let is_trunc = (flag_bits & MSG_TRUNC) != 0;

    // Clamp to MAX_RW_SIZE, matching sys_read/sys_write. Keep
    // this after fd/capability/namespace/rights/type validation so a zero-size
    // request cannot turn an invalid handle into a false success.
    if len > MAX_RW_SIZE {
        return Err(SyscallError::EINVAL);
    }

    // TCP recv() semantics require a NULL source-address pointer. Validate the
    // operation shape before touching any user range or receive queue.
    if is_tcp && !src_addr.is_null() {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if is_udp && !src_addr.is_null() && addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }

    // Validate a non-empty destination before a transactional
    // receive can expose data. A zero-length buffer may be NULL and performs no
    // payload copy, but UDP still consumes one whole datagram after optional
    // source-address copyout succeeds.
    if len != 0 {
        validate_user_ptr_mut(buf, len)?;
    }

    // Determine timeout (0 for non-blocking, SO_RCVTIMEO if set, else blocking)
    let (timeout, has_rcvtimeo) = resolve_recv_timeout(&socket, nonblock, flag_bits);
    let map_recv_err = |error: net::RecvTransactionError<SyscallError>| match error {
        net::RecvTransactionError::Socket(net::SocketError::Timeout) if has_rcvtimeo => {
            SyscallError::EAGAIN
        }
        net::RecvTransactionError::Socket(error) => socket_error_to_syscall(error),
        net::RecvTransactionError::Commit(error) => error,
    };

    // TCP: recv() semantics when src_addr is NULL (connected socket)
    if is_tcp {
        let copied = net::socket_table()
            .tcp_recv_with_commit_peek(&socket, &ctx, cap_id, len, timeout, is_peek, |data| {
                if !data.is_empty() {
                    copy_to_user(buf, data)?;
                }
                Ok(())
            })
            .map_err(map_recv_err)?;
        return Ok(copied);
    }

    // Keep the exact datagram queued until payload and optional source address
    // have both copied successfully. A fault may leave partial destination
    // bytes, but retry observes the same source packet instead of data loss.
    let mut orig_len = 0usize;
    let copied = net::socket_table()
        .recv_from_udp_with_commit_peek(&socket, &ctx, cap_id, timeout, is_peek, |pkt| {
            if !src_addr.is_null() {
                if socket.domain == net::SocketDomain::Inet6 {
                    let src6 = pkt
                        .src_ip6
                        .unwrap_or_else(|| net::Ipv6Addr::from_ipv4_mapped(pkt.src_ip).0);
                    let sockaddr6 = SockAddrIn6::from_addr(src6, pkt.src_port, pkt.src_scope_id);
                    write_sockaddr_in6(&sockaddr6, src_addr as *mut u8, addrlen)?;
                } else {
                    let sockaddr = SockAddrIn::from_addr(pkt.src_ip.0, pkt.src_port);
                    write_sockaddr_in(&sockaddr, src_addr, addrlen)?;
                }
            }
            let payload = pkt.payload();
            orig_len = payload.len();
            let copied = core::cmp::min(len, payload.len());
            if copied != 0 {
                let copy = payload.get(..copied).ok_or(SyscallError::EIO)?;
                copy_to_user(buf, copy)?;
            }
            Ok(copied)
        })
        .map_err(map_recv_err)?;
    Ok(if is_trunc { orig_len } else { copied })
}

/// Shared vectored socket receive core for `sys_readv` and `sys_recvmsg`.
///
/// Returns `(bytes_copied, msg_flags)` where `msg_flags` sets `MSG_TRUNC` when
/// a UDP datagram was larger than the total iovec capacity.
pub(super) fn recv_vsock_into_iovecs(
    vsock: &super::vsock_sock::ResolvedVsockFd,
    iovs: &[Iovec],
    total_cap: usize,
    flag_bits: u32,
    msg_name_out: Option<(*mut u8, u32)>,
    msg_hdr_user: Option<*mut MsgHdr>,
) -> SyscallResult {
    let out_namelen = msg_name_out.map(|_| 0u32);
    let mut header_written = false;
    let mut commit = |slice: &[u8]| -> Result<(), SyscallError> {
        if !slice.is_empty() {
            copy_slice_to_iovecs(iovs, slice)?;
        }
        if let Some(hdr_ptr) = msg_hdr_user {
            write_msghdr_out_fields(hdr_ptr, out_namelen, 0)?;
            header_written = true;
        }
        Ok(())
    };
    let n =
        super::vsock_sock::sys_vsock_recv_with_commit(vsock, total_cap, flag_bits, &mut commit)?;
    if !header_written {
        if let Some(hdr_ptr) = msg_hdr_user {
            write_msghdr_out_fields(hdr_ptr, out_namelen, 0)?;
        }
    }
    Ok(n)
}

pub(super) fn recv_socket_into_iovecs_resolved(
    resolved: &ResolvedSocketFd,
    iovs: &[Iovec],
    total_cap: usize,
    flag_bits: u32,
    msg_name_out: Option<(*mut u8, u32)>,
    msg_hdr_user: Option<*mut MsgHdr>,
) -> SyscallResult {
    recv_socket_into_iovecs_with_control_resolved(
        resolved,
        iovs,
        total_cap,
        flag_bits,
        msg_name_out,
        None,
        msg_hdr_user,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn recv_socket_into_iovecs_with_control_resolved(
    resolved: &ResolvedSocketFd,
    iovs: &[Iovec],
    total_cap: usize,
    flag_bits: u32,
    msg_name_out: Option<(*mut u8, u32)>,
    msg_control_out: Option<(*mut u8, usize)>,
    msg_hdr_user: Option<*mut MsgHdr>,
) -> SyscallResult {
    let (cap_id, entry, socket, nonblock, ctx) = match resolved {
        ResolvedSocketFd::Unix {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx,
            cred: _,
        } => {
            return recv_unix_into_iovecs_resolved(
                *cap_id,
                entry,
                sock,
                *nonblock,
                ctx,
                iovs,
                total_cap,
                flag_bits,
                msg_name_out,
                None,
                msg_hdr_user,
            );
        }
        ResolvedSocketFd::Vsock(vsock) => {
            return recv_vsock_into_iovecs(
                vsock,
                iovs,
                total_cap,
                flag_bits,
                msg_name_out,
                msg_hdr_user,
            );
        }
        ResolvedSocketFd::Netlink {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx,
        } => {
            if !entry.rights.allows(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            if total_cap > MAX_RW_SIZE {
                return Err(SyscallError::EINVAL);
            }
            let lsm_ctx = sock.lsm_ctx(Some(*cap_id));
            lsm::hook_net_recv(ctx, &lsm_ctx, total_cap).map_err(lsm_error_to_syscall)?;
            let peek = (flag_bits & MSG_PEEK) != 0;
            let trunc_ret = (flag_bits & MSG_TRUNC) != 0;
            let dontwait = *nonblock || (flag_bits & MSG_DONTWAIT) != 0;
            return netlink_sock::netlink_recv_with_commit_blocking(
                sock,
                peek,
                dontwait,
                |data, _| {
                    let full_len = data.len();
                    let mut copied = 0usize;
                    for iov in iovs.iter() {
                        if copied >= full_len {
                            break;
                        }
                        if iov.iov_len == 0 {
                            continue;
                        }
                        let n = core::cmp::min(iov.iov_len, full_len - copied);
                        validate_user_ptr_mut(iov.iov_base as *mut u8, n)?;
                        copy_to_user(iov.iov_base as *mut u8, &data[copied..copied + n])?;
                        copied += n;
                    }
                    Ok(if trunc_ret { full_len } else { copied })
                },
            );
        }
        ResolvedSocketFd::Packet {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx,
        } => {
            if !entry.rights.allows(cap::CapRights::READ) {
                return Err(SyscallError::EACCES);
            }
            if total_cap > MAX_RW_SIZE {
                return Err(SyscallError::EINVAL);
            }
            let lsm_ctx = sock.lsm_ctx(Some(*cap_id));
            lsm::hook_net_recv(ctx, &lsm_ctx, total_cap).map_err(lsm_error_to_syscall)?;
            let copy_cap = total_cap.min(net::packet_sock::MAX_PACKET_FRAME_BYTES);
            let mut kbuf = if copy_cap > 0 {
                mm::AdmittedVec::<u8>::try_zeroed(mm::HeapClass::SocketPayload, copy_cap)
                    .map_err(|_| SyscallError::ENOMEM)?
            } else {
                mm::AdmittedVec::new(mm::HeapClass::SocketPayload)
            };
            let peek = (flag_bits & MSG_PEEK) != 0;
            let trunc_ret = (flag_bits & MSG_TRUNC) != 0;
            let dontwait = *nonblock || (flag_bits & MSG_DONTWAIT) != 0;
            return packet_sock::packet_recv_with_commit_blocking(
                sock,
                kbuf.as_mut_slice(),
                peek,
                dontwait,
                |slice, orig_len, _| {
                    let mut off = 0usize;
                    for iov in iovs.iter() {
                        if off >= slice.len() {
                            break;
                        }
                        if iov.iov_len == 0 {
                            continue;
                        }
                        let n = core::cmp::min(iov.iov_len, slice.len() - off);
                        validate_user_ptr_mut(iov.iov_base as *mut u8, n)?;
                        copy_to_user(iov.iov_base as *mut u8, &slice[off..off + n])?;
                        off += n;
                    }
                    Ok(if trunc_ret { orig_len } else { slice.len() })
                },
            );
        }
        ResolvedSocketFd::Inet {
            cap_id,
            entry,
            socket,
            nonblock,
            ctx,
        } => (*cap_id, entry, socket, *nonblock, ctx),
    };

    if !entry.rights.allows(cap::CapRights::READ) {
        return Err(SyscallError::EACCES);
    }

    let is_tcp = socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp;
    let is_udp = socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp;
    if !is_tcp && !is_udp {
        return Err(SyscallError::EOPNOTSUPP);
    }

    if total_cap > MAX_RW_SIZE {
        return Err(SyscallError::EINVAL);
    }

    let is_peek = (flag_bits & MSG_PEEK) != 0;
    let is_trunc = (flag_bits & MSG_TRUNC) != 0;
    if total_cap != 0 && !(is_tcp && is_trunc) {
        validate_iovecs_writable(iovs, total_cap)?;
    }

    let (timeout, has_rcvtimeo) = resolve_recv_timeout(socket, nonblock, flag_bits);
    let map_recv_err = |error: net::RecvTransactionError<SyscallError>| match error {
        net::RecvTransactionError::Socket(net::SocketError::Timeout) if has_rcvtimeo => {
            SyscallError::EAGAIN
        }
        net::RecvTransactionError::Socket(error) => socket_error_to_syscall(error),
        net::RecvTransactionError::Commit(error) => error,
    };

    if is_tcp {
        let mut wrote_msghdr = false;
        let copied = net::socket_table()
            .tcp_recv_with_commit_peek_ts(
                socket,
                ctx,
                cap_id,
                total_cap,
                timeout,
                is_peek,
                |data, rx_ts| {
                    if !is_trunc && !data.is_empty() {
                        copy_slice_to_iovecs(iovs, data)?;
                    }
                    if let Some(user_msg) = msg_hdr_user {
                        let (ctrl_written, ctrunc) =
                            write_inet_recv_cmsgs(socket, None, Some(rx_ts), msg_control_out)?;
                        let out_flags = if ctrunc { MSG_CTRUNC as i32 } else { 0 };
                        write_msghdr_out_fields_full(user_msg, None, ctrl_written, out_flags)?;
                        wrote_msghdr = true;
                    }
                    Ok(())
                },
            )
            .map_err(map_recv_err)?;
        if !wrote_msghdr {
            if let Some(user_msg) = msg_hdr_user {
                write_msghdr_out_fields_full(user_msg, None, 0, 0)?;
            }
        }
        return Ok(copied);
    }

    net::socket_table()
        .recv_from_udp_with_commit_peek(socket, ctx, cap_id, timeout, is_peek, |pkt| {
            let mut out_namelen: Option<u32> = None;
            if let Some((name_ptr, name_cap)) = msg_name_out {
                if !name_ptr.is_null() {
                    if socket.domain == net::SocketDomain::Inet6 {
                        let src6 = pkt
                            .src_ip6
                            .unwrap_or_else(|| net::Ipv6Addr::from_ipv4_mapped(pkt.src_ip).0);
                        let sockaddr6 =
                            SockAddrIn6::from_addr(src6, pkt.src_port, pkt.src_scope_id);
                        let addr_bytes = encode_sockaddr_in6_bytes(&sockaddr6);
                        let write_len = core::cmp::min(name_cap as usize, addr_bytes.len());
                        if write_len > 0 {
                            validate_user_ptr_mut(name_ptr, write_len)?;
                            copy_to_user(name_ptr, &addr_bytes[..write_len])?;
                        }
                        out_namelen = Some(addr_bytes.len() as u32);
                    } else {
                        let sockaddr = SockAddrIn::from_addr(pkt.src_ip.0, pkt.src_port);
                        let mut addr_bytes = [0u8; 16];
                        addr_bytes[0..2].copy_from_slice(&sockaddr.sin_family.to_ne_bytes());
                        addr_bytes[2..4].copy_from_slice(&sockaddr.sin_port.to_ne_bytes());
                        addr_bytes[4..8].copy_from_slice(&sockaddr.sin_addr);
                        let write_len = core::cmp::min(name_cap as usize, addr_bytes.len());
                        if write_len > 0 {
                            validate_user_ptr_mut(name_ptr, write_len)?;
                            copy_to_user(name_ptr, &addr_bytes[..write_len])?;
                        }
                        out_namelen = Some(addr_bytes.len() as u32);
                    }
                }
            }
            let payload = pkt.payload();
            let copied = core::cmp::min(total_cap, payload.len());
            if copied != 0 {
                let copy = payload.get(..copied).ok_or(SyscallError::EIO)?;
                copy_slice_to_iovecs(iovs, copy)?;
            }
            let mut out_flags = if payload.len() > total_cap {
                MSG_TRUNC as i32
            } else {
                0
            };
            if let Some(user_msg) = msg_hdr_user {
                let (ctrl_written, ctrunc) =
                    write_inet_recv_cmsgs(socket, Some(pkt), None, msg_control_out)?;
                if ctrunc {
                    out_flags |= MSG_CTRUNC as i32;
                }
                write_msghdr_out_fields_full(user_msg, out_namelen, ctrl_written, out_flags)?;
            }
            // The caller may request the datagram length even when the iovecs
            // hold only a prefix. This also supplies recvmmsg's msg_len.
            Ok(if flag_bits & MSG_TRUNC != 0 {
                payload.len()
            } else {
                copied
            })
        })
        .map_err(map_recv_err)
}

/// Fault-tolerant decode of Linux x86_64 `struct msghdr` (56 bytes) from user space.
pub(super) fn read_msghdr_from_user(user_msg: *const MsgHdr) -> Result<MsgHdr, SyscallError> {
    if user_msg.is_null() {
        return Err(SyscallError::EFAULT);
    }
    validate_user_ptr(user_msg as *const u8, core::mem::size_of::<MsgHdr>())?;
    let mut raw = [0u8; 56];
    copy_from_user(&mut raw, user_msg as *const u8)?;
    Ok(MsgHdr {
        msg_name: usize::from_ne_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]) as *mut u8,
        msg_namelen: u32::from_ne_bytes([raw[8], raw[9], raw[10], raw[11]]),
        _pad0: u32::from_ne_bytes([raw[12], raw[13], raw[14], raw[15]]),
        msg_iov: usize::from_ne_bytes([
            raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
        ]) as *const Iovec,
        msg_iovlen: usize::from_ne_bytes([
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
        ]),
        msg_control: usize::from_ne_bytes([
            raw[32], raw[33], raw[34], raw[35], raw[36], raw[37], raw[38], raw[39],
        ]) as *mut u8,
        msg_controllen: usize::from_ne_bytes([
            raw[40], raw[41], raw[42], raw[43], raw[44], raw[45], raw[46], raw[47],
        ]),
        msg_flags: i32::from_ne_bytes([raw[48], raw[49], raw[50], raw[51]]),
        _pad1: u32::from_ne_bytes([raw[52], raw[53], raw[54], raw[55]]),
    })
}

/// Write `msg_namelen` (when updated), `msg_controllen = 0`, and `msg_flags` back to user `msghdr`.
pub(super) fn write_msghdr_out_fields(
    user_msg: *mut MsgHdr,
    out_namelen: Option<u32>,
    out_flags: i32,
) -> Result<(), SyscallError> {
    let base = user_msg as usize;
    if let Some(namelen) = out_namelen {
        let ptr = base
            .checked_add(core::mem::offset_of!(MsgHdr, msg_namelen))
            .ok_or(SyscallError::EFAULT)? as *mut u8;
        validate_user_ptr_mut(ptr, 4)?;
        copy_to_user(ptr, &namelen.to_ne_bytes())?;
    }
    let ctrl_ptr = base
        .checked_add(core::mem::offset_of!(MsgHdr, msg_controllen))
        .ok_or(SyscallError::EFAULT)? as *mut u8;
    validate_user_ptr_mut(ctrl_ptr, 8)?;
    copy_to_user(ctrl_ptr, &0usize.to_ne_bytes())?;

    let flags_ptr = base
        .checked_add(core::mem::offset_of!(MsgHdr, msg_flags))
        .ok_or(SyscallError::EFAULT)? as *mut u8;
    validate_user_ptr_mut(flags_ptr, 4)?;
    copy_to_user(flags_ptr, &out_flags.to_ne_bytes())?;
    Ok(())
}

/// Shared `MSG_FASTOPEN` implicit-connect send helper for `sendto(2)` and `sendmsg(2)`.
#[allow(clippy::too_many_arguments)]
fn send_tcp_fastopen_to_addr(
    entry: &cap::CapEntry,
    socket: &net::SocketArc,
    ctx: &lsm::ProcessCtx,
    cap_id: cap::CapId,
    dest_addr: *const u8,
    addrlen: u32,
    slice: &[u8],
    nonblock: bool,
    flag_bits: u32,
) -> SyscallResult {
    if !entry.rights.allows(cap::CapRights::CONNECT) {
        return Err(SyscallError::EACCES);
    }
    if socket.local_port().is_none() && !entry.rights.allows(cap::CapRights::BIND) {
        return Err(SyscallError::EACCES);
    }
    match socket.tcp_state() {
        Some(net::TcpState::SynSent | net::TcpState::SynReceived) => {
            return Err(SyscallError::EALREADY);
        }
        Some(_) => return Err(SyscallError::EISCONN),
        None if socket.has_deferred_tfo_connect() => return Err(SyscallError::EISCONN),
        None => {}
    }
    let (dst_ip, dst_port) = if socket.domain == net::SocketDomain::Inet6 {
        let dest6 = read_sockaddr_in6(dest_addr, addrlen)?;
        if dest6.sin6_family != AF_INET6 as u16 {
            return Err(SyscallError::EAFNOSUPPORT);
        }
        let port = dest6.port();
        if port == 0 {
            return Err(SyscallError::EINVAL);
        }
        let dst_ip6 = net::Ipv6Addr(dest6.sin6_addr);
        if let Some(v4) = dst_ip6.to_ipv4_mapped() {
            if socket.ipv6_v6only() {
                return Err(SyscallError::ENETUNREACH);
            }
            (normalize_v4_dst_ip(v4), port)
        } else {
            return Err(SyscallError::ENETUNREACH);
        }
    } else {
        let dest = read_sockaddr_in(dest_addr as *const SockAddrIn, addrlen)?;
        if dest.sin_family != AF_INET as u16 {
            return Err(SyscallError::EAFNOSUPPORT);
        }
        let port = dest.port();
        if port == 0 {
            return Err(SyscallError::EINVAL);
        }
        (normalize_v4_dst_ip(net::Ipv4Addr(dest.ip_bytes())), port)
    };
    super::uring_security::landlock_check_tcp(dst_port, 2)?;
    if let Some(hooks) = net::bpf_net_hooks() {
        if hooks.has_active_cgroup_inet() {
            let family = if socket.domain == net::SocketDomain::Inet6 {
                10
            } else {
                2
            };
            if !hooks.run_cgroup_inet_egress(socket.cgroup_id, slice, family, 6) {
                return Err(SyscallError::EPERM);
            }
        }
    }
    let eff_nonblock = nonblock || (flag_bits & MSG_DONTWAIT) != 0;
    let tfo_sent = complete_tcp_v4_connect(
        socket,
        ctx,
        cap_id,
        dst_ip,
        dst_port,
        eff_nonblock,
        slice,
        true,
    )?;
    if tfo_sent >= slice.len() || (tfo_sent > 0 && eff_nonblock) {
        return Ok(tfo_sent);
    }
    match send_tcp_payload(
        socket,
        ctx,
        cap_id,
        &slice[tfo_sent..],
        eff_nonblock,
        flag_bits & !MSG_FASTOPEN,
    ) {
        Ok(rem) => Ok(tfo_sent + rem),
        Err(_) if tfo_sent > 0 => Ok(tfo_sent),
        Err(e) => Err(e),
    }
}

/// sys_sendmsg - Send message on a socket using scatter-gather `msghdr` (syscall 46).
///
/// Resolves `fd` ONCE via `resolve_socket_fd_unified` covering all socket families
/// (`Inet`, `Unix`, `Netlink`, `Packet`, `Vsock`) in a single `Process` lock pass
/// (`#449` kc-socket-syscalls-15).
pub(super) fn sys_sendmsg(fd: i32, msg: *const MsgHdr, flags: i32) -> SyscallResult {
    let resolved = match resolve_socket_fd_unified(fd, None, true)? {
        SocketFdLookup::NotFound => return Err(SyscallError::EBADF),
        SocketFdLookup::NotSocket => return Err(SyscallError::ENOTSOCK),
        SocketFdLookup::Resolved(r) => r,
    };
    sys_sendmsg_resolved(&resolved, msg, flags).map(|(sent, _)| sent)
}

/// Internal `sendmsg` operating on a pre-resolved [`ResolvedSocketFd`], returning
/// `(bytes_sent, has_remaining)` so `sendmmsg` resolves `fd` once for the entire
/// batch and stops immediately after a partial stream send (Linux `net/socket.c`).
#[inline(never)]
fn sys_sendmsg_resolved(
    resolved: &ResolvedSocketFd,
    msg: *const MsgHdr,
    flags: i32,
) -> Result<(usize, bool), SyscallError> {
    let flag_bits = flags as u32;
    let (cap_id, entry, socket, nonblock, ctx) = match resolved {
        ResolvedSocketFd::Unix {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx,
            cred,
        } => {
            return sys_unix_sendmsg_resolved(
                *cap_id, entry, sock, *nonblock, ctx, *cred, msg, flag_bits,
            );
        }
        ResolvedSocketFd::Netlink {
            cap_id,
            entry,
            sock,
            ctx,
            ..
        } => {
            return sys_netlink_sendmsg_resolved(*cap_id, entry, sock, ctx, msg, flag_bits)
                .map(|n| (n, false));
        }
        ResolvedSocketFd::Packet {
            cap_id,
            entry,
            sock,
            ctx,
            ..
        } => {
            return sys_packet_sendmsg_resolved(*cap_id, entry, sock, ctx, msg, flag_bits)
                .map(|n| (n, false));
        }
        ResolvedSocketFd::Vsock(vsock) => {
            if flag_bits & !(MSG_DONTWAIT | MSG_NOSIGNAL) != 0 {
                return Err(SyscallError::EINVAL);
            }
            if !vsock.rights.allows(cap::CapRights::WRITE) {
                return Err(SyscallError::EACCES);
            }
            let hdr = read_msghdr_from_user(msg)?;
            if hdr.msg_controllen != 0 {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;
            let data = gather_iovecs_from_user(
                &iov_array,
                mm::HeapClass::SocketPayload,
                MAX_RW_SIZE,
                SyscallError::EMSGSIZE,
            )?;
            let sent = super::vsock_sock::sys_vsock_send_slice(vsock, &data, flag_bits)?;
            return Ok((sent, sent < data.len()));
        }
        ResolvedSocketFd::Inet {
            cap_id,
            entry,
            socket,
            nonblock,
            ctx,
        } => (*cap_id, entry, socket, *nonblock, ctx),
    };
    if flag_bits & !(MSG_DONTWAIT | MSG_NOSIGNAL | MSG_FASTOPEN | MSG_ZEROCOPY) != 0 {
        return Err(SyscallError::EINVAL);
    }

    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }

    let is_tcp = socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp;
    let is_udp = socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp;
    if !is_tcp && !is_udp {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if (flag_bits & MSG_FASTOPEN) != 0 && !is_tcp {
        return Err(SyscallError::EINVAL);
    }

    let hdr = read_msghdr_from_user(msg)?;
    let send_cmsg = parse_inet_send_cmsgs(
        socket,
        is_udp,
        hdr.msg_control as *const u8,
        hdr.msg_controllen,
    )?;

    let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;

    let zerocopy_active = (flag_bits & MSG_ZEROCOPY) != 0 && socket.zerocopy();
    if zerocopy_active && !socket.can_accept_zerocopy_completion() {
        return Err(SyscallError::ENOBUFS);
    }
    let tx_flags = flag_bits & !MSG_ZEROCOPY;
    let send_res: SyscallResult = (|| {
        let has_name = !hdr.msg_name.is_null() && hdr.msg_namelen != 0;
        if !has_name {
            if is_udp && socket.domain == net::SocketDomain::Inet4 {
                let (Some(rip), Some(rport)) = (socket.remote_ip(), socket.remote_port()) else {
                    return Err(SyscallError::EDESTADDRREQ);
                };
                let dst_ip = normalize_v4_dst_ip(net::Ipv4Addr(rip));
                let data = gather_iovecs_from_user(
                    &iov_array,
                    mm::HeapClass::SocketPayload,
                    UDP_MAX_PAYLOAD,
                    SyscallError::EMSGSIZE,
                )?;
                return send_udp_payload_with_cmsg(
                    socket,
                    ctx,
                    cap_id,
                    dst_ip,
                    rport,
                    &data,
                    Some(&send_cmsg),
                );
            }
            if is_udp && socket.domain == net::SocketDomain::Inet6 {
                let Some((rip6, rport, rscope, rscope_stale)) = socket.remote_v6_for_send() else {
                    return Err(SyscallError::EDESTADDRREQ);
                };
                if rscope_stale {
                    return Err(SyscallError::ENODEV);
                }
                let dst_ip6 = net::Ipv6Addr(rip6);
                let data = gather_iovecs_from_user(
                    &iov_array,
                    mm::HeapClass::SocketPayload,
                    UDP_MAX_PAYLOAD,
                    SyscallError::EMSGSIZE,
                )?;
                if let Some(v4) = dst_ip6.to_ipv4_mapped() {
                    if socket.ipv6_v6only() {
                        return Err(SyscallError::ENETUNREACH);
                    }
                    let mapped_cmsg = send_cmsg.translate_for_v4_mapped()?;
                    return send_udp_payload_with_cmsg(
                        socket,
                        ctx,
                        cap_id,
                        v4,
                        rport,
                        &data,
                        Some(&mapped_cmsg),
                    );
                }
                if send_cmsg.has_ip_cmsg || send_cmsg.has_ipv6_mapped_pktinfo {
                    return Err(SyscallError::EINVAL);
                }
                if let Some(src6) = send_cmsg.ipv6_src_override {
                    let valid_src = net::socket_table()
                        .is_valid_ipv6_src_for_send(
                            socket,
                            dst_ip6,
                            Some(rscope),
                            true,
                            send_cmsg.ipv6_ifindex_override,
                            src6,
                        )
                        .map_err(socket_error_to_syscall)?;
                    if !valid_src {
                        return Err(SyscallError::EADDRNOTAVAIL);
                    }
                }
                return net::socket_table()
                    .send_udp_v6_loopback_opts(
                        socket,
                        ctx,
                        cap_id,
                        dst_ip6,
                        rport,
                        net::UdpV6SendOpts {
                            scope_id: Some(rscope),
                            connected_scope: true,
                            src_ip6: send_cmsg.ipv6_src_override,
                            out_ifindex: send_cmsg.ipv6_ifindex_override,
                            hop_limit: send_cmsg.ipv6_hoplimit_override,
                            tclass: send_cmsg.ipv6_tclass_override,
                            gso_size: send_cmsg.udp_gso_override,
                        },
                        &data,
                    )
                    .map_err(socket_error_to_syscall);
            }
            if !is_tcp {
                return Err(SyscallError::EDESTADDRREQ);
            }
            if (tx_flags & MSG_FASTOPEN) != 0 {
                return Err(SyscallError::EDESTADDRREQ);
            }
            let data = gather_iovecs_from_user_clamped(
                &iov_array,
                mm::HeapClass::SocketPayload,
                net::tcp::TCP_MAX_SEND_SIZE,
            )?;
            if data.is_empty() {
                if is_native_v6_peer(socket) {
                    return net::socket_table()
                        .tcp_v6_send_loopback(socket, ctx, cap_id, &[])
                        .map_err(socket_error_to_syscall);
                }
                let (bytes_sent, segments) = net::socket_table()
                    .tcp_send(socket, ctx, cap_id, &[])
                    .map_err(socket_error_to_syscall)?;
                debug_assert_eq!(bytes_sent, 0);
                debug_assert!(segments.is_empty());
                return Ok(0);
            }
            return send_tcp_payload(socket, ctx, cap_id, &data, nonblock, tx_flags);
        }

        if is_tcp && (tx_flags & MSG_FASTOPEN) != 0 {
            let data = gather_iovecs_from_user_clamped(
                &iov_array,
                mm::HeapClass::SocketPayload,
                net::tcp::TCP_MAX_SEND_SIZE,
            )?;
            return send_tcp_fastopen_to_addr(
                entry,
                socket,
                ctx,
                cap_id,
                hdr.msg_name as *const u8,
                hdr.msg_namelen,
                &data,
                nonblock,
                tx_flags,
            );
        }

        if !is_udp {
            return Err(SyscallError::EOPNOTSUPP);
        }

        if socket.local_port().is_none() && !entry.rights.allows(cap::CapRights::BIND) {
            return Err(SyscallError::EACCES);
        }

        if socket.domain == net::SocketDomain::Inet6 {
            let dest6 = read_sockaddr_in6(hdr.msg_name as *const u8, hdr.msg_namelen)?;
            if dest6.sin6_family != AF_INET6 as u16 {
                return Err(SyscallError::EAFNOSUPPORT);
            }
            let dst_port = dest6.port();
            if dst_port == 0 {
                return Err(SyscallError::EINVAL);
            }
            let dst_ip6 = net::Ipv6Addr(dest6.sin6_addr);
            let data = gather_iovecs_from_user(
                &iov_array,
                mm::HeapClass::SocketPayload,
                UDP_MAX_PAYLOAD,
                SyscallError::EMSGSIZE,
            )?;
            if let Some(v4) = dst_ip6.to_ipv4_mapped() {
                if socket.ipv6_v6only() {
                    return Err(SyscallError::ENETUNREACH);
                }
                let mapped_cmsg = send_cmsg.translate_for_v4_mapped()?;
                return send_udp_payload_with_cmsg(
                    socket,
                    ctx,
                    cap_id,
                    v4,
                    dst_port,
                    &data,
                    Some(&mapped_cmsg),
                );
            }
            if send_cmsg.has_ip_cmsg || send_cmsg.has_ipv6_mapped_pktinfo {
                return Err(SyscallError::EINVAL);
            }
            if dest6.sin6_scope_id != 0 {
                let _ = resolve_ifindex_primary_ip_in_ns(socket.net_ns_id.0, dest6.sin6_scope_id)?;
            }
            if let Some(src6) = send_cmsg.ipv6_src_override {
                let valid_src = net::socket_table()
                    .is_valid_ipv6_src_for_send(
                        socket,
                        dst_ip6,
                        Some(dest6.sin6_scope_id),
                        false,
                        send_cmsg.ipv6_ifindex_override,
                        src6,
                    )
                    .map_err(socket_error_to_syscall)?;
                if !valid_src {
                    return Err(SyscallError::EADDRNOTAVAIL);
                }
            }
            return net::socket_table()
                .send_udp_v6_loopback_opts(
                    socket,
                    ctx,
                    cap_id,
                    dst_ip6,
                    dst_port,
                    net::UdpV6SendOpts {
                        scope_id: Some(dest6.sin6_scope_id),
                        connected_scope: false,
                        src_ip6: send_cmsg.ipv6_src_override,
                        out_ifindex: send_cmsg.ipv6_ifindex_override,
                        hop_limit: send_cmsg.ipv6_hoplimit_override,
                        tclass: send_cmsg.ipv6_tclass_override,
                        gso_size: send_cmsg.udp_gso_override,
                    },
                    &data,
                )
                .map_err(socket_error_to_syscall);
        }

        let dest = read_sockaddr_in(hdr.msg_name as *const SockAddrIn, hdr.msg_namelen)?;
        if dest.sin_family != AF_INET as u16 {
            return Err(SyscallError::EAFNOSUPPORT);
        }
        let dst_port = dest.port();
        if dst_port == 0 {
            return Err(SyscallError::EINVAL);
        }
        let dst_ip = normalize_v4_dst_ip(net::Ipv4Addr(dest.ip_bytes()));

        let data = gather_iovecs_from_user(
            &iov_array,
            mm::HeapClass::SocketPayload,
            UDP_MAX_PAYLOAD,
            SyscallError::EMSGSIZE,
        )?;
        send_udp_payload_with_cmsg(
            socket,
            ctx,
            cap_id,
            dst_ip,
            dst_port,
            &data,
            Some(&send_cmsg),
        )
    })();
    let requested_len = iov_array
        .iter()
        .fold(0usize, |acc, v| acc.saturating_add(v.iov_len));
    if zerocopy_active {
        if let Ok(sent) = send_res {
            if sent > 0 {
                let _ = socket.record_zerocopy_send(true);
            }
        }
    }
    if matches!(send_res, Err(SyscallError::EPIPE)) && (flag_bits & MSG_NOSIGNAL) == 0 {
        if let Some(pid) = current_pid() {
            let _ = crate::signal::send_signal_kernel_thread(pid, crate::signal::Signal::SIGPIPE);
        }
    }
    send_res.map(|sent| (sent, is_tcp && sent < requested_len))
}

/// sys_recvmsg - Receive message from a socket into scatter-gather `msghdr` (syscall 47).
///
/// Resolves `fd` ONCE via `resolve_socket_fd_unified` covering all socket families
/// (`Inet`, `Unix`, `Netlink`, `Packet`, `Vsock`) in a single `Process` lock pass
/// (`#449` kc-socket-syscalls-15).
pub(super) fn sys_recvmsg(fd: i32, msg: *mut MsgHdr, flags: i32) -> SyscallResult {
    let resolved = match resolve_socket_fd_unified(fd, None, false)? {
        SocketFdLookup::NotFound => return Err(SyscallError::EBADF),
        SocketFdLookup::NotSocket => return Err(SyscallError::ENOTSOCK),
        SocketFdLookup::Resolved(r) => r,
    };
    sys_recvmsg_resolved(&resolved, msg, flags)
}

#[inline(never)]
fn sys_recvmsg_resolved(
    resolved: &ResolvedSocketFd,
    msg: *mut MsgHdr,
    flags: i32,
) -> SyscallResult {
    let flag_bits = flags as u32;
    let (entry, socket) = match resolved {
        ResolvedSocketFd::Netlink {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx,
        } => {
            return sys_netlink_recvmsg_resolved(
                *cap_id, entry, sock, *nonblock, ctx, msg, flag_bits,
            );
        }
        ResolvedSocketFd::Packet {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx,
        } => {
            return sys_packet_recvmsg_resolved(
                *cap_id, entry, sock, *nonblock, ctx, msg, flag_bits,
            );
        }
        ResolvedSocketFd::Vsock(vsock) => {
            if flag_bits & !(MSG_DONTWAIT | MSG_PEEK) != 0 {
                return Err(SyscallError::EINVAL);
            }
            let hdr = read_msghdr_from_user(msg as *const MsgHdr)?;
            if (hdr.msg_namelen as i32) < 0 {
                return Err(SyscallError::EINVAL);
            }
            let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;
            let total_cap = iovec_total_len(&iov_array)?;
            if total_cap > MAX_RW_SIZE {
                return Err(SyscallError::EINVAL);
            }
            let name_out = if hdr.msg_name.is_null() {
                None
            } else {
                Some((hdr.msg_name, hdr.msg_namelen))
            };
            return recv_vsock_into_iovecs(
                vsock,
                &iov_array,
                total_cap,
                flag_bits,
                name_out,
                Some(msg),
            );
        }
        ResolvedSocketFd::Unix {
            cap_id,
            entry,
            sock,
            nonblock,
            ctx,
            cred: _,
        } => {
            let hdr = read_msghdr_from_user(msg as *const MsgHdr)?;
            if (hdr.msg_namelen as i32) < 0 {
                return Err(SyscallError::EINVAL);
            }
            let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;
            let total_cap = iovec_total_len(&iov_array)?;
            if total_cap > MAX_RW_SIZE {
                return Err(SyscallError::EINVAL);
            }
            let name_out = if hdr.msg_name.is_null() {
                None
            } else {
                Some((hdr.msg_name, hdr.msg_namelen))
            };
            let control_out = if hdr.msg_control.is_null() || hdr.msg_controllen == 0 {
                None
            } else {
                Some((hdr.msg_control, hdr.msg_controllen))
            };
            return recv_unix_into_iovecs_resolved(
                *cap_id,
                entry,
                sock,
                *nonblock,
                ctx,
                &iov_array,
                total_cap,
                flag_bits,
                name_out,
                control_out,
                Some(msg),
            );
        }
        ResolvedSocketFd::Inet { entry, socket, .. } => (entry, socket),
    };
    if flag_bits & !(MSG_DONTWAIT | MSG_PEEK | MSG_ERRQUEUE | MSG_TRUNC) != 0 {
        return Err(SyscallError::EINVAL);
    }

    let hdr = read_msghdr_from_user(msg as *const MsgHdr)?;
    if (hdr.msg_namelen as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }

    // Linux `MSG_ERRQUEUE` (always non-blocking): pop pending `MSG_ZEROCOPY`
    // completion notifications and serialize `cmsghdr + sock_extended_err`.
    if (flag_bits & MSG_ERRQUEUE) != 0 {
        if !entry.rights.allows(cap::CapRights::READ) {
            return Err(SyscallError::EACCES);
        }
        let base = msg as usize;
        let ctrl_len_ptr = base
            .checked_add(core::mem::offset_of!(MsgHdr, msg_controllen))
            .ok_or(SyscallError::EFAULT)? as *mut u8;
        let flags_ptr = base
            .checked_add(core::mem::offset_of!(MsgHdr, msg_flags))
            .ok_or(SyscallError::EFAULT)? as *mut u8;
        validate_user_ptr_mut(ctrl_len_ptr, 8)?;
        validate_user_ptr_mut(flags_ptr, 4)?;
        let name_len_ptr = if !hdr.msg_name.is_null() {
            let p = base
                .checked_add(core::mem::offset_of!(MsgHdr, msg_namelen))
                .ok_or(SyscallError::EFAULT)? as *mut u8;
            validate_user_ptr_mut(p, 4)?;
            Some(p)
        } else {
            None
        };
        if hdr.msg_controllen >= ZEROCOPY_ERRQUEUE_CMSG_LEN {
            if hdr.msg_control.is_null() {
                return Err(SyscallError::EFAULT);
            }
            validate_user_ptr_mut(hdr.msg_control, ZEROCOPY_ERRQUEUE_CMSG_LEN)?;
        }

        let Some(notif) = socket.pop_zerocopy_completion() else {
            return Err(SyscallError::EAGAIN);
        };
        let encoded = encode_zerocopy_errqueue_cmsg(socket.domain, notif);
        let write_res: Result<(), SyscallError> = (|| {
            let (out_ctrl_len, out_flags) = if hdr.msg_controllen >= ZEROCOPY_ERRQUEUE_CMSG_LEN {
                copy_to_user(hdr.msg_control, &encoded)?;
                (ZEROCOPY_ERRQUEUE_CMSG_LEN, MSG_ERRQUEUE as i32)
            } else {
                (0usize, (MSG_ERRQUEUE | MSG_CTRUNC) as i32)
            };
            if let Some(p) = name_len_ptr {
                copy_to_user(p, &0u32.to_ne_bytes())?;
            }
            copy_to_user(ctrl_len_ptr, &out_ctrl_len.to_ne_bytes())?;
            copy_to_user(flags_ptr, &out_flags.to_ne_bytes())?;
            Ok(())
        })();
        if let Err(err) = write_res {
            socket.restore_zerocopy_front(notif);
            return Err(err);
        }
        return Ok(0);
    }

    let iov_array = copy_iovec_array_from_user(hdr.msg_iov, hdr.msg_iovlen)?;
    let total_cap = iovec_total_len(&iov_array)?;
    if total_cap > MAX_RW_SIZE {
        return Err(SyscallError::EINVAL);
    }

    let name_out = if hdr.msg_name.is_null() {
        None
    } else {
        Some((hdr.msg_name, hdr.msg_namelen))
    };
    let control_out = if hdr.msg_controllen == 0 {
        None
    } else {
        Some((hdr.msg_control, hdr.msg_controllen))
    };

    recv_socket_into_iovecs_with_control_resolved(
        resolved,
        &iov_array,
        total_cap,
        flag_bits,
        name_out,
        control_out,
        Some(msg),
    )
}

/// Maximum number of messages processed in a single `sendmmsg`/`recvmmsg` call
/// (matches Linux `UIO_MAXIOV`).
const MMSG_MAX_VLEN: usize = 1024;

/// `sendmmsg(sockfd, msgvec, vlen, flags)` (Linux x86_64 syscall 307).
///
/// Resolves `fd` ONCE before the batch loop via `resolve_socket_fd_unified`
/// (`#449` kc-socket-syscalls-15) and sends up to `min(vlen, 1024)` messages,
/// storing each transmitted byte count into `msgvec[i].msg_len`.
pub(super) fn sys_sendmmsg(fd: i32, msgvec: *mut MMsgHdr, vlen: u32, flags: u32) -> SyscallResult {
    if (flags & !(MSG_DONTWAIT | MSG_NOSIGNAL | MSG_ZEROCOPY)) != 0 {
        return Err(SyscallError::EINVAL);
    }
    let resolved = match resolve_socket_fd_unified(fd, None, true)? {
        SocketFdLookup::NotFound => return Err(SyscallError::EBADF),
        SocketFdLookup::NotSocket => return Err(SyscallError::ENOTSOCK),
        SocketFdLookup::Resolved(r) => r,
    };
    let count = (vlen as usize).min(MMSG_MAX_VLEN);
    if count == 0 {
        return Ok(0);
    }
    if msgvec.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let base_addr = msgvec as usize;
    let stride = core::mem::size_of::<MMsgHdr>();
    let mut datagrams: usize = 0;

    for i in 0..count {
        let elem_addr = base_addr
            .checked_add(i.checked_mul(stride).ok_or(SyscallError::EFAULT)?)
            .ok_or(SyscallError::EFAULT)?;
        let hdr_ptr = elem_addr as *const MsgHdr;
        let len_ptr = elem_addr
            .checked_add(core::mem::offset_of!(MMsgHdr, msg_len))
            .ok_or(SyscallError::EFAULT)? as *mut u8;

        match sys_sendmsg_resolved(&resolved, hdr_ptr, flags as i32) {
            Ok((sent, has_remaining)) => {
                let len_u32 = sent.min(u32::MAX as usize) as u32;
                if crate::usercopy::copy_to_user_safe(len_ptr, &len_u32.to_ne_bytes()).is_err() {
                    if datagrams > 0 {
                        return Ok(datagrams);
                    }
                    return Err(SyscallError::EFAULT);
                }
                datagrams += 1;
                if has_remaining {
                    break;
                }
            }
            Err(err) => {
                if datagrams > 0 {
                    return Ok(datagrams);
                }
                return Err(err);
            }
        }
    }
    Ok(datagrams)
}

/// `recvmmsg(sockfd, msgvec, vlen, flags, timeout)` (Linux x86_64 syscall 299).
///
/// Resolves `fd` ONCE before the batch loop via `resolve_socket_fd_unified`
/// (`#449` kc-socket-syscalls-15) and receives up to `min(vlen, 1024)` messages,
/// supporting `MSG_WAITFORONE` and an optional relative `struct timespec` timeout.
pub(super) fn sys_recvmmsg(
    fd: i32,
    msgvec: *mut MMsgHdr,
    vlen: u32,
    flags: u32,
    timeout: *mut u8,
) -> SyscallResult {
    let supported_flags = MSG_DONTWAIT | MSG_WAITFORONE | MSG_PEEK | MSG_TRUNC | MSG_CMSG_CLOEXEC;
    if (flags & !supported_flags) != 0 {
        return Err(SyscallError::EINVAL);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let saved_restart_deadline = super::ptrace::take_ptrace_restart_deadline(pid, 299);
    let wait_for_one = (flags & MSG_WAITFORONE) != 0;
    let mut per_msg_flags = flags & !MSG_WAITFORONE;

    let deadline_ns: Option<u64> = if !timeout.is_null() {
        let mut raw = [0u8; 16];
        crate::usercopy::copy_from_user_safe(&mut raw, timeout as *const u8)
            .map_err(|_| SyscallError::EFAULT)?;
        let tv_sec = i64::from_ne_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        let tv_nsec = i64::from_ne_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        if tv_sec < 0 || !(0..1_000_000_000).contains(&tv_nsec) {
            return Err(SyscallError::EINVAL);
        }
        let timeout_ns = (tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(tv_nsec as u64);
        Some(
            saved_restart_deadline
                .unwrap_or_else(|| crate::time::monotonic_ns().saturating_add(timeout_ns)),
        )
    } else {
        None
    };

    let resolved = match resolve_socket_fd_unified(fd, None, false)? {
        SocketFdLookup::NotFound => return Err(SyscallError::EBADF),
        SocketFdLookup::NotSocket => return Err(SyscallError::ENOTSOCK),
        SocketFdLookup::Resolved(r) => r,
    };
    if resolved.is_nonblocking() {
        per_msg_flags |= MSG_DONTWAIT;
    }
    let count = (vlen as usize).min(MMSG_MAX_VLEN);
    if count == 0 {
        return Ok(0);
    }
    if msgvec.is_null() {
        return Err(SyscallError::EFAULT);
    }

    let base_addr = msgvec as usize;
    let stride = core::mem::size_of::<MMsgHdr>();
    let mut datagrams: usize = 0;

    enum RecvMmsgStep {
        Got(usize),
        DeadlineExpired,
        Err(SyscallError),
    }

    for i in 0..count {
        let elem_addr = base_addr
            .checked_add(i.checked_mul(stride).ok_or(SyscallError::EFAULT)?)
            .ok_or(SyscallError::EFAULT)?;
        let hdr_ptr = elem_addr as *mut MsgHdr;
        let len_ptr = elem_addr
            .checked_add(core::mem::offset_of!(MMsgHdr, msg_len))
            .ok_or(SyscallError::EFAULT)? as *mut u8;

        let step = if let Some(deadline) = deadline_ns {
            if (per_msg_flags & MSG_DONTWAIT) != 0 {
                match sys_recvmsg_resolved(&resolved, hdr_ptr, per_msg_flags as i32) {
                    Ok(n) => RecvMmsgStep::Got(n),
                    Err(e) => RecvMmsgStep::Err(e),
                }
            } else {
                // Bounded timed receive loop: try non-blocking first, then wait
                // via the event-driven poll hub until `deadline`.
                let mut immediate_retries: u32 = 0;
                loop {
                    match sys_recvmsg_resolved(
                        &resolved,
                        hdr_ptr,
                        (per_msg_flags | MSG_DONTWAIT) as i32,
                    ) {
                        Ok(n) => break RecvMmsgStep::Got(n),
                        Err(SyscallError::EAGAIN) => {
                            if super::should_interrupt_blocking_wait(pid) {
                                break RecvMmsgStep::Err(SyscallError::EINTR);
                            }
                            let now = crate::time::monotonic_ns();
                            if now >= deadline {
                                break RecvMmsgStep::DeadlineExpired;
                            }
                            let rem_ns = deadline - now;
                            let rem_ms = rem_ns.div_ceil(1_000_000);
                            let mut entry = [PollEntry {
                                fd,
                                events: crate::poll::POLLIN,
                                revents: 0,
                                kind: FdKind::Nval,
                                psi_event_gen: 0,
                            }];
                            match poll_wait_loop(pid, &mut entry, Some(rem_ms), false, None) {
                                Ok(0) => {
                                    // Poll timeout expired — re-check monotonic deadline.
                                    if crate::time::monotonic_ns() >= deadline {
                                        break RecvMmsgStep::DeadlineExpired;
                                    }
                                }
                                Ok(_) => {
                                    // Defense-in-depth against spurious poll readiness:
                                    // if only HUP/ERR/NVAL fired without POLLIN or retries
                                    // repeat without progress, yield and check signals so
                                    // ring-0 can never spin unkillably.
                                    if (entry[0].revents & crate::poll::POLLIN) == 0 {
                                        break RecvMmsgStep::Err(SyscallError::EAGAIN);
                                    }
                                    immediate_retries = immediate_retries.saturating_add(1);
                                    if immediate_retries > 2 {
                                        if super::should_interrupt_blocking_wait(pid) {
                                            break RecvMmsgStep::Err(SyscallError::EINTR);
                                        }
                                        yield_with_deferred_work();
                                    }
                                }
                                Err(e) => break RecvMmsgStep::Err(e),
                            }
                        }
                        Err(e) => break RecvMmsgStep::Err(e),
                    }
                }
            }
        } else {
            match sys_recvmsg_resolved(&resolved, hdr_ptr, per_msg_flags as i32) {
                Ok(n) => RecvMmsgStep::Got(n),
                Err(e) => RecvMmsgStep::Err(e),
            }
        };

        match step {
            RecvMmsgStep::Got(recvd) => {
                let len_u32 = recvd.min(u32::MAX as usize) as u32;
                if crate::usercopy::copy_to_user_safe(len_ptr, &len_u32.to_ne_bytes()).is_err() {
                    if datagrams > 0 {
                        break;
                    }
                    return Err(SyscallError::EFAULT);
                }
                datagrams += 1;
                if wait_for_one {
                    per_msg_flags |= MSG_DONTWAIT;
                }
                if let Some(deadline) = deadline_ns {
                    if crate::time::monotonic_ns() >= deadline {
                        break;
                    }
                }
            }
            RecvMmsgStep::DeadlineExpired => {
                // Timed out: update remaining timeout to {0, 0} and return datagrams
                // received so far (0 if none, matching Linux recvmmsg(2)).
                break;
            }
            RecvMmsgStep::Err(err) => {
                if datagrams > 0 {
                    break;
                }
                if err == SyscallError::EINTR {
                    if let Some(deadline) = deadline_ns {
                        super::ptrace::save_ptrace_restart_deadline(pid, 299, deadline);
                    }
                }
                return Err(err);
            }
        }
    }

    if let Some(deadline) = deadline_ns {
        let now = crate::time::monotonic_ns();
        let rem_ns = deadline.saturating_sub(now);
        let tv_sec = (rem_ns / 1_000_000_000) as i64;
        let tv_nsec = (rem_ns % 1_000_000_000) as i64;
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&tv_sec.to_ne_bytes());
        out[8..16].copy_from_slice(&tv_nsec.to_ne_bytes());
        let _ = crate::usercopy::copy_to_user_safe(timeout, &out);
    }

    Ok(datagrams)
}

/// Single-lock resolution of a socket descriptor for metadata syscalls
/// (`getsockname`, `getpeername`, `setsockopt`, `getsockopt`).
///
/// Replaces the previous 3–4 separate `PROCESS_TABLE.read()` + `Process.lock()`
/// passes (`try_unix_handle_from_fd` -> `socket_handle_from_fd` -> `resolve_socket`
/// -> `lsm_current_process_ctx`) with ONE `Process` lock acquisition.
enum ResolvedSocketMeta {
    Inet {
        cap_id: cap::CapId,
        socket: net::SocketArc,
        lsm_ctx: Option<lsm::ProcessCtx>,
    },
    Unix {
        cap_id: cap::CapId,
        socket: Arc<crate::unix_socket::UnixSocketState>,
        lsm_ctx: Option<lsm::ProcessCtx>,
    },
}

fn resolve_socket_meta_fd(
    fd: i32,
    entry_proc: Option<&ProcessArc>,
    need_lsm_ctx: bool,
) -> Result<ResolvedSocketMeta, SyscallError> {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }

    enum RawMeta {
        Inet {
            cap_id: cap::CapId,
            socket_id: u64,
            caller_ns_id: cap::NamespaceId,
            lsm_ctx: Option<lsm::ProcessCtx>,
        },
        Unix {
            cap_id: cap::CapId,
            unix_id: u64,
            cached_sock: Option<Arc<crate::unix_socket::UnixSocketState>>,
            caller_ns_id: cap::NamespaceId,
            lsm_ctx: Option<lsm::ProcessCtx>,
        },
    }

    let want_lsm = need_lsm_ctx && !lsm::is_permissive_noop();
    let resolve_locked_proc = |proc: &crate::process::Process| -> Result<RawMeta, SyscallError> {
        let fd_obj = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let any = fd_obj.as_any();
        if let Some(unix_file) = any.downcast_ref::<UnixSocketFile>() {
            let cap_id = unix_file.cap_id_val();
            let unix_id = unix_file.unix_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let cached_sock = unix_file.cached_sock_upgrade();
            let lsm_ctx = if want_lsm {
                Some(lsm_process_ctx_from(&proc)?)
            } else {
                None
            };
            Ok(RawMeta::Unix {
                cap_id,
                unix_id,
                cached_sock,
                caller_ns_id,
                lsm_ctx,
            })
        } else if let Some(sock_file) = any.downcast_ref::<SocketFile>() {
            let cap_id = sock_file.cap_id_val();
            let socket_id = sock_file.socket_id;
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            match &entry.object {
                cap::CapObject::Socket(ref h) if h.socket_id == socket_id => {}
                _ => return Err(SyscallError::ENOTSOCK),
            }
            let caller_ns_id = proc.net_ns.id();
            let lsm_ctx = if want_lsm {
                Some(lsm_process_ctx_from(&proc)?)
            } else {
                None
            };
            Ok(RawMeta::Inet {
                cap_id,
                socket_id,
                caller_ns_id,
                lsm_ctx,
            })
        } else {
            Err(SyscallError::ENOTSOCK)
        }
    };

    let raw = match entry_proc {
        Some(p) => {
            let proc = p.lock();
            resolve_locked_proc(&proc)?
        }
        None => {
            let cpu = cpu_local::current_cpu_id();
            let pid = crate::process::current_pid_on_cpu(cpu).ok_or(SyscallError::ESRCH)?;
            let fast = if !want_lsm || lsm::is_permissive_noop() {
                crate::process::with_current_files_and_cap_locked_on_cpu(
                    cpu,
                    pid,
                    |files, cap_table, caller_ns_id| {
                        let fd_obj = files.get_fd_direct(fd).ok_or(SyscallError::EBADF)?;
                        let any = fd_obj.as_any();
                        if let Some(unix_file) = any.downcast_ref::<UnixSocketFile>() {
                            let cap_id = unix_file.cap_id_val();
                            let unix_id = unix_file.unix_id;
                            cap_table
                                .with_entry(cap_id, |entry| match &entry.object {
                                    cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {
                                        Ok(())
                                    }
                                    _ => Err(SyscallError::ENOTSOCK),
                                })
                                .map_err(cap_error_to_syscall)??;
                            Ok(RawMeta::Unix {
                                cap_id,
                                unix_id,
                                cached_sock: unix_file.cached_sock_upgrade(),
                                caller_ns_id,
                                lsm_ctx: None,
                            })
                        } else if let Some(sock_file) = any.downcast_ref::<SocketFile>() {
                            let cap_id = sock_file.cap_id_val();
                            let socket_id = sock_file.socket_id;
                            cap_table
                                .with_entry(cap_id, |entry| match &entry.object {
                                    cap::CapObject::Socket(ref h) if h.socket_id == socket_id => {
                                        Ok(())
                                    }
                                    _ => Err(SyscallError::ENOTSOCK),
                                })
                                .map_err(cap_error_to_syscall)??;
                            Ok(RawMeta::Inet {
                                cap_id,
                                socket_id,
                                caller_ns_id,
                                lsm_ctx: None,
                            })
                        } else {
                            Err(SyscallError::ENOTSOCK)
                        }
                    },
                )
            } else {
                None
            };
            match fast {
                Some(res) => res?,
                None => crate::process::with_current_process_locked_on_cpu(cpu, pid, |proc| {
                    resolve_locked_proc(proc)
                })
                .ok_or(SyscallError::ESRCH)??,
            }
        }
    };

    match raw {
        RawMeta::Inet {
            cap_id,
            socket_id,
            caller_ns_id,
            lsm_ctx,
        } => {
            let socket = net::socket_table()
                .get(socket_id)
                .ok_or(SyscallError::EBADF)?;
            if socket.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            Ok(ResolvedSocketMeta::Inet {
                cap_id,
                socket,
                lsm_ctx,
            })
        }
        RawMeta::Unix {
            cap_id,
            unix_id,
            cached_sock,
            caller_ns_id,
            lsm_ctx,
        } => {
            let socket = match cached_sock {
                Some(s) => s,
                None => crate::unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?,
            };
            if socket.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            Ok(ResolvedSocketMeta::Unix {
                cap_id,
                socket,
                lsm_ctx,
            })
        }
    }
}

/// Fast-leaf `getsockname(51)` using pre-verified `(files_ptr, cap_ptr, net_ns_id)`
/// and `on_cpu` usercopy (skips `resolve_socket_meta_fd` + redundant CPU/PID lookups).
/// Tier-1 fast-leaf IPv4 UDP loopback `sendto(44)` (zero `Process.lock()`,
/// stack staging buffer, direct loopback delivery with firewall/conntrack parity).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_sendto_udp_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    net_ns_id: cap::NamespaceId,
    fd: i32,
    buf: *const u8,
    len: usize,
    flags: u32,
    dest_addr: *const SockAddrIn,
    addrlen: u32,
) -> Option<SyscallResult> {
    if files_ptr == 0
        || cap_ptr == 0
        || fd < 0
        || (flags & !(MSG_DONTWAIT | MSG_NOSIGNAL)) != 0
        || dest_addr.is_null()
        || (addrlen as usize) < core::mem::size_of::<SockAddrIn>()
        || len > 4096
        || !lsm::is_permissive_noop()
        || net::bpf_net_hooks().is_some_and(|h| h.has_active_cgroup_inet())
    {
        return None;
    }
    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let fd_obj = files.get_fd_direct(fd)?;
            let sock_file = fd_obj.as_any().downcast_ref::<SocketFile>()?;
            let cap_id = sock_file.cap_id_val();
            let socket_id = sock_file.socket_id;
            let ok = cap_table
                .with_entry(cap_id, |entry| match &entry.object {
                    cap::CapObject::Socket(ref h)
                        if h.socket_id == socket_id
                            && entry.rights.allows(cap::CapRights::WRITE) =>
                    {
                        Ok(())
                    }
                    _ => Err(()),
                })
                .ok()
                .and_then(|r| r.ok())
                .is_some();
            if !ok {
                return None;
            }
            Some((cap_id, socket_id))
        })
    }?;
    let (cap_id, socket_id) = resolved;
    let socket = net::socket_table().get(socket_id)?;
    if socket.net_ns_id != net_ns_id
        || socket.domain != net::SocketDomain::Inet4
        || socket.ty != net::SocketType::Dgram
        || socket.proto != net::SocketProtocol::Udp
        || socket.local_port().is_none()
    {
        return None;
    }
    let mut addr_raw = [0u8; core::mem::size_of::<SockAddrIn>()];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut addr_raw, dest_addr as *const u8)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    // lint-repr-c-copy: allow (SockAddrIn is 16B dense Linux ABI struct)
    let dest: SockAddrIn = unsafe { core::ptr::read_unaligned(addr_raw.as_ptr().cast()) };
    if dest.sin_family != AF_INET as u16 {
        return Some(Err(SyscallError::EAFNOSUPPORT));
    }
    let dst_port = dest.port();
    if dst_port == 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let dst_ip = net::Ipv4Addr(dest.ip_bytes());
    if !dst_ip.is_loopback() {
        return None;
    }
    let mut stack = [core::mem::MaybeUninit::<u8>::uninit(); 4096];
    let payload: &[u8] = if len > 0 {
        if crate::usercopy::copy_from_user_uninit_on_cpu(cpu, pid, &mut stack[..len], buf).is_err()
        {
            return Some(Err(SyscallError::EFAULT));
        }
        // SAFETY: `copy_from_user_uninit_on_cpu` initialized `stack[..len]`.
        // lint-repr-c-copy: allow (raw initialized byte staging buffer)
        unsafe { core::slice::from_raw_parts(stack.as_ptr().cast::<u8>(), len) }
    } else {
        &[]
    };
    if net::bpf_net_hooks().is_some_and(|h| h.has_active_cgroup_inet()) {
        return None;
    }
    let src_ip = net::select_source_ip(socket.local_ip(), dst_ip, socket.net_ns_id.0);
    let dummy_ctx = lsm::ProcessCtx::new(pid, pid, 0, 0, 0, 0);
    match net::socket_table().send_udp_v4_loopback_fast(
        &socket, &dummy_ctx, cap_id, src_ip, dst_ip, dst_port, payload,
    ) {
        Ok(Some(sent)) => Some(Ok(sent)),
        Ok(None) => None,
        Err(net::LoopbackUdpFastError::Socket(e)) => Some(Err(socket_error_to_syscall(e))),
        Err(net::LoopbackUdpFastError::Tx(e)) => Some(Err(tx_error_to_syscall(e))),
    }
}

/// Tier-1 fast-leaf IPv4 UDP non-blocking-ready `recvfrom(45)` (zero `Process.lock()`,
/// single fused `copy_to_user_iov_on_cpu` for `(src_addr, addrlen, payload)`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_recvfrom_udp_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    net_ns_id: cap::NamespaceId,
    fd: i32,
    buf: *mut u8,
    len: usize,
    flags: u32,
    src_addr: *mut SockAddrIn,
    addrlen: *mut u32,
) -> Option<SyscallResult> {
    if files_ptr == 0
        || cap_ptr == 0
        || fd < 0
        || (flags & !MSG_DONTWAIT) != 0
        || len > MAX_RW_SIZE
        || !lsm::is_permissive_noop()
    {
        return None;
    }
    if !src_addr.is_null() && addrlen.is_null() {
        return Some(Err(SyscallError::EFAULT));
    }
    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let fd_obj = files.get_fd_direct(fd)?;
            let sock_file = fd_obj.as_any().downcast_ref::<SocketFile>()?;
            let cap_id = sock_file.cap_id_val();
            let socket_id = sock_file.socket_id;
            let ok = cap_table
                .with_entry(cap_id, |entry| match &entry.object {
                    cap::CapObject::Socket(ref h)
                        if h.socket_id == socket_id
                            && entry.rights.allows(cap::CapRights::READ) =>
                    {
                        Ok(())
                    }
                    _ => Err(()),
                })
                .ok()
                .and_then(|r| r.ok())
                .is_some();
            if !ok {
                return None;
            }
            Some((cap_id, socket_id))
        })
    }?;
    let (cap_id, socket_id) = resolved;
    let socket = net::socket_table().get(socket_id)?;
    let nonblock = (socket.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
    if socket.net_ns_id != net_ns_id
        || socket.domain != net::SocketDomain::Inet4
        || socket.ty != net::SocketType::Dgram
        || socket.proto != net::SocketProtocol::Udp
    {
        return None;
    }
    let provided_addrlen: usize = if !src_addr.is_null() {
        let mut lb = [0u8; 4];
        if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut lb, addrlen as *const u8)
            .is_err()
        {
            return Some(Err(SyscallError::EFAULT));
        }
        let v = u32::from_ne_bytes(lb);
        if (v as i32) < 0 {
            return Some(Err(SyscallError::EINVAL));
        }
        (v as usize).min(core::mem::size_of::<SockAddrIn>())
    } else {
        0
    };
    let dummy_ctx = lsm::ProcessCtx::new(pid, pid, 0, 0, 0, 0);
    let res = net::socket_table().recv_from_udp_with_commit(
        &socket,
        &dummy_ctx,
        cap_id,
        Some(0),
        |pkt| {
            let payload = pkt.payload();
            let copied = core::cmp::min(len, payload.len());
            let copy_slice = payload.get(..copied).ok_or(SyscallError::EIO)?;
            if !src_addr.is_null() {
                let sockaddr = SockAddrIn::from_addr(pkt.src_ip.0, pkt.src_port);
                // lint-repr-c-copy: allow (SockAddrIn is 16B dense Linux ABI struct)
                let addr_bytes = unsafe {
                    core::slice::from_raw_parts(
                        &sockaddr as *const SockAddrIn as *const u8,
                        core::mem::size_of::<SockAddrIn>(),
                    )
                };
                let actual_len = (core::mem::size_of::<SockAddrIn>() as u32).to_ne_bytes();
                let mut segs: [(*mut u8, &[u8]); 3] = [
                    (core::ptr::null_mut(), &[]),
                    (core::ptr::null_mut(), &[]),
                    (core::ptr::null_mut(), &[]),
                ];
                let mut nseg = 0usize;
                if provided_addrlen > 0 {
                    segs[nseg] = (src_addr as *mut u8, &addr_bytes[..provided_addrlen]);
                    nseg += 1;
                }
                segs[nseg] = (addrlen as *mut u8, &actual_len);
                nseg += 1;
                if copied > 0 {
                    segs[nseg] = (buf, copy_slice);
                    nseg += 1;
                }
                crate::usercopy::copy_to_user_segs_on_cpu(cpu, pid, &segs[..nseg])
                    .map_err(|_| SyscallError::EFAULT)?;
            } else if copied > 0 {
                crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, buf, copy_slice)
                    .map_err(|_| SyscallError::EFAULT)?;
            }
            Ok(copied)
        },
    );
    match res {
        Ok(copied) => Some(Ok(copied)),
        Err(net::RecvTransactionError::Socket(net::SocketError::WouldBlock)) => {
            if nonblock || (flags & MSG_DONTWAIT) != 0 {
                Some(Err(SyscallError::EAGAIN))
            } else {
                None
            }
        }
        Err(net::RecvTransactionError::Socket(e)) => Some(Err(socket_error_to_syscall(e))),
        Err(net::RecvTransactionError::Commit(e)) => Some(Err(e)),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_getsockname_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    net_ns_id: cap::NamespaceId,
    fd: i32,
    addr: *mut SockAddrIn,
    addrlen: *mut u32,
) -> Option<SyscallResult> {
    if files_ptr == 0 || cap_ptr == 0 || fd < 0 || addr.is_null() || addrlen.is_null() {
        return None;
    }
    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let Some(fd_obj) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            let any = fd_obj.as_any();
            let Some(sock_file) = any.downcast_ref::<SocketFile>() else {
                return None;
            };
            let cap_id = sock_file.cap_id_val();
            let socket_id = sock_file.socket_id;
            let cap_ok = cap_table
                .with_entry(cap_id, |entry| match &entry.object {
                    cap::CapObject::Socket(ref h) if h.socket_id == socket_id => Ok(()),
                    _ => Err(SyscallError::ENOTSOCK),
                })
                .map_err(cap_error_to_syscall);
            match cap_ok {
                Ok(Ok(())) => Some(Ok(socket_id)),
                Ok(Err(e)) | Err(e) => Some(Err(e)),
            }
        })
    }?;
    let socket_id = match resolved {
        Ok(id) => id,
        Err(e) => return Some(Err(e)),
    };
    let Some(socket) = net::socket_table().get(socket_id) else {
        return Some(Err(SyscallError::EBADF));
    };
    if socket.net_ns_id != net_ns_id {
        return Some(Err(SyscallError::EACCES));
    }
    if socket.domain == net::SocketDomain::Inet6 {
        return None;
    }
    let mut len_bytes = [0u8; 4];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut len_bytes, addrlen as *const u8)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let provided_len = u32::from_ne_bytes(len_bytes);
    if (provided_len as i32) < 0 {
        return Some(Err(SyscallError::EINVAL));
    }
    let ip = socket.local_ip().unwrap_or([0, 0, 0, 0]);
    let port = socket.local_port().unwrap_or(0);
    let out = SockAddrIn::from_addr(ip, port);
    // lint-repr-c-copy: allow (no-padding: SockAddrIn {u16,u16,[u8;4],[u8;8]} = 16 bytes)
    let addr_bytes = unsafe {
        core::slice::from_raw_parts(
            &out as *const SockAddrIn as *const u8,
            core::mem::size_of::<SockAddrIn>(),
        )
    };
    let copy_len = (provided_len as usize).min(addr_bytes.len());
    let actual_len = (addr_bytes.len() as u32).to_ne_bytes();
    if copy_len > 0 {
        let segs: [(*mut u8, &[u8]); 2] = [
            (addr as *mut u8, &addr_bytes[..copy_len]),
            (addrlen as *mut u8, &actual_len),
        ];
        if crate::usercopy::copy_to_user_segs_on_cpu(cpu, pid, &segs).is_err() {
            return Some(Err(SyscallError::EFAULT));
        }
    } else if crate::usercopy::copy_to_user_safe_on_cpu(cpu, pid, addrlen as *mut u8, &actual_len)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    Some(Ok(0))
}

/// sys_getsockname - Get local address bound to a socket (syscall 51).
pub(super) fn sys_getsockname(
    fd: i32,
    addr: *mut SockAddrIn,
    addrlen: *mut u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    if let Some(vsock) = super::vsock_sock::try_vsock_from_fd(fd)? {
        return super::vsock_sock::sys_vsock_getsockname(&vsock, addr as *mut u8, addrlen);
    }
    if let Some((cap_id, netlink_id, _)) = try_netlink_handle_from_fd(fd)? {
        let (_entry, sock) = resolve_netlink_socket(cap_id, netlink_id)?;
        return sys_netlink_getsockname(sock, addr as *mut u8, addrlen);
    }
    if let Some((cap_id, packet_id, _)) = try_packet_handle_from_fd(fd)? {
        let (_entry, sock) = resolve_packet_socket(cap_id, packet_id)?;
        return sys_packet_getsockname(sock, addr as *mut u8, addrlen);
    }
    let socket = match resolve_socket_meta_fd(fd, entry_proc, false)? {
        ResolvedSocketMeta::Unix { socket, .. } => {
            return sys_unix_getsockname_resolved(socket, addr as *mut u8, addrlen);
        }
        ResolvedSocketMeta::Inet { socket, .. } => socket,
    };

    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }

    if socket.domain == net::SocketDomain::Inet6 {
        let ip6 = socket.local_ip6().unwrap_or([0u8; 16]);
        let port = socket.local_port().unwrap_or(0);
        let out = SockAddrIn6::from_addr(ip6, port, 0);
        write_sockaddr_in6(&out, addr as *mut u8, addrlen)?;
        return Ok(0);
    }

    let ip = socket.local_ip().unwrap_or([0, 0, 0, 0]);
    let port = socket.local_port().unwrap_or(0);
    let out = SockAddrIn::from_addr(ip, port);
    write_sockaddr_in(&out, addr, addrlen)?;
    Ok(0)
}

/// Tier-1 fast-leaf `getpeername(52)` for IPv4 INET and `AF_UNIX` sockets using
/// pre-verified `(files_ptr, cap_ptr, net_ns_id)` and on-CPU usercopy.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_getpeername_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    net_ns_id: cap::NamespaceId,
    fd: i32,
    addr: *mut SockAddrIn,
    addrlen: *mut u32,
) -> Option<SyscallResult> {
    if files_ptr == 0 || cap_ptr == 0 || fd < 0 || addr.is_null() || addrlen.is_null() {
        return None;
    }
    enum PeerTarget {
        Inet(u64),
        Unix {
            unix_id: u64,
            cached_sock: Option<Arc<crate::unix_socket::UnixSocketState>>,
        },
    }
    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let Some(fd_obj) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            let any = fd_obj.as_any();
            if let Some(sock_file) = any.downcast_ref::<SocketFile>() {
                let cap_id = sock_file.cap_id_val();
                let socket_id = sock_file.socket_id;
                let cap_ok = cap_table
                    .with_entry(cap_id, |entry| match &entry.object {
                        cap::CapObject::Socket(ref h) if h.socket_id == socket_id => Ok(()),
                        _ => Err(SyscallError::ENOTSOCK),
                    })
                    .map_err(cap_error_to_syscall);
                return match cap_ok {
                    Ok(Ok(())) => Some(Ok(PeerTarget::Inet(socket_id))),
                    Ok(Err(e)) | Err(e) => Some(Err(e)),
                };
            }
            if let Some(usf) = any.downcast_ref::<UnixSocketFile>() {
                let cap_id = usf.cap_id_val();
                let unix_id = usf.unix_id;
                let cap_ok = cap_table
                    .with_entry(cap_id, |entry| match &entry.object {
                        cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => Ok(()),
                        _ => Err(SyscallError::ENOTSOCK),
                    })
                    .map_err(cap_error_to_syscall);
                return match cap_ok {
                    Ok(Ok(())) => Some(Ok(PeerTarget::Unix {
                        unix_id,
                        cached_sock: usf.cached_sock_upgrade(),
                    })),
                    Ok(Err(e)) | Err(e) => Some(Err(e)),
                };
            }
            if any.is::<NetlinkSocketFile>() || any.is::<PacketSocketFile>() {
                return None;
            }
            Some(Err(SyscallError::ENOTSOCK))
        })
    }?;
    let target = match resolved {
        Ok(t) => t,
        Err(e) => return Some(Err(e)),
    };

    match target {
        PeerTarget::Inet(socket_id) => {
            let Some(socket) = net::socket_table().get(socket_id) else {
                return Some(Err(SyscallError::EBADF));
            };
            if socket.net_ns_id != net_ns_id {
                return Some(Err(SyscallError::EACCES));
            }
            if socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp {
                match socket.tcp_state() {
                    Some(
                        net::TcpState::Established
                        | net::TcpState::CloseWait
                        | net::TcpState::FinWait1
                        | net::TcpState::FinWait2
                        | net::TcpState::Closing
                        | net::TcpState::LastAck
                        | net::TcpState::TimeWait,
                    ) => {}
                    _ => return Some(Err(SyscallError::ENOTCONN)),
                }
            }
            if socket.domain == net::SocketDomain::Inet6 {
                return None;
            }
            let (rip, rport) = match (socket.remote_ip(), socket.remote_port()) {
                (Some(ip), Some(port)) if port != 0 => (ip, port),
                _ => return Some(Err(SyscallError::ENOTCONN)),
            };
            let mut len_bytes = [0u8; 4];
            if crate::usercopy::copy_from_user_safe_on_cpu(
                cpu,
                pid,
                &mut len_bytes,
                addrlen as *const u8,
            )
            .is_err()
            {
                return Some(Err(SyscallError::EFAULT));
            }
            let provided_len = u32::from_ne_bytes(len_bytes);
            if (provided_len as i32) < 0 {
                return Some(Err(SyscallError::EINVAL));
            }
            let out = SockAddrIn::from_addr(rip, rport);
            // lint-repr-c-copy: allow (no-padding: SockAddrIn {u16,u16,[u8;4],[u8;8]} = 16 bytes)
            let addr_bytes = unsafe {
                core::slice::from_raw_parts(
                    &out as *const SockAddrIn as *const u8,
                    core::mem::size_of::<SockAddrIn>(),
                )
            };
            let copy_len = (provided_len as usize).min(addr_bytes.len());
            let actual_len = (addr_bytes.len() as u32).to_ne_bytes();
            if copy_len > 0 {
                let segs: [(*mut u8, &[u8]); 2] = [
                    (addr as *mut u8, &addr_bytes[..copy_len]),
                    (addrlen as *mut u8, &actual_len),
                ];
                if crate::usercopy::copy_to_user_segs_on_cpu(cpu, pid, &segs).is_err()
                    && (crate::usercopy::copy_to_user_safe(
                        addr as *mut u8,
                        &addr_bytes[..copy_len],
                    )
                    .is_err()
                        || crate::usercopy::copy_to_user_safe(addrlen as *mut u8, &actual_len)
                            .is_err())
                {
                    return Some(Err(SyscallError::EFAULT));
                }
            } else if crate::usercopy::copy_to_user_safe_on_cpu(
                cpu,
                pid,
                addrlen as *mut u8,
                &actual_len,
            )
            .is_err()
            {
                return Some(Err(SyscallError::EFAULT));
            }
            Some(Ok(0))
        }
        PeerTarget::Unix {
            unix_id,
            cached_sock,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => match crate::unix_socket::get_unix_socket(unix_id) {
                    Some(s) => s,
                    None => return Some(Err(SyscallError::EBADF)),
                },
            };
            if sock.net_ns_id != net_ns_id {
                return Some(Err(SyscallError::EACCES));
            }
            let peer = match sock.peer_bound_addr() {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            let mut len_bytes = [0u8; 4];
            if crate::usercopy::copy_from_user_safe_on_cpu(
                cpu,
                pid,
                &mut len_bytes,
                addrlen as *const u8,
            )
            .is_err()
            {
                return Some(Err(SyscallError::EFAULT));
            }
            let provided_len = u32::from_ne_bytes(len_bytes);
            if (provided_len as i32) < 0 {
                return Some(Err(SyscallError::EINVAL));
            }
            let mut wire = [0u8; 2 + crate::unix_socket::UNIX_PATH_MAX];
            let actual_len = peer.encode_wire(&mut wire);
            let copy_len = (provided_len as usize).min(actual_len);
            let actual_bytes = (actual_len as u32).to_ne_bytes();
            if copy_len > 0 {
                let segs: [(*mut u8, &[u8]); 2] = [
                    (addr as *mut u8, &wire[..copy_len]),
                    (addrlen as *mut u8, &actual_bytes),
                ];
                if crate::usercopy::copy_to_user_segs_on_cpu(cpu, pid, &segs).is_err()
                    && (crate::usercopy::copy_to_user_safe(addr as *mut u8, &wire[..copy_len])
                        .is_err()
                        || crate::usercopy::copy_to_user_safe(addrlen as *mut u8, &actual_bytes)
                            .is_err())
                {
                    return Some(Err(SyscallError::EFAULT));
                }
            } else if crate::usercopy::copy_to_user_safe_on_cpu(
                cpu,
                pid,
                addrlen as *mut u8,
                &actual_bytes,
            )
            .is_err()
            {
                return Some(Err(SyscallError::EFAULT));
            }
            Some(Ok(0))
        }
    }
}

/// sys_getpeername - Get remote peer address of a connected socket (syscall 52).
pub(super) fn sys_getpeername(
    fd: i32,
    addr: *mut SockAddrIn,
    addrlen: *mut u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    if let Some(vsock) = super::vsock_sock::try_vsock_from_fd(fd)? {
        return super::vsock_sock::sys_vsock_getpeername(&vsock, addr as *mut u8, addrlen);
    }
    if let Some((cap_id, netlink_id, _)) = try_netlink_handle_from_fd(fd)? {
        let (_entry, sock) = resolve_netlink_socket(cap_id, netlink_id)?;
        return sys_netlink_getpeername(sock, addr as *mut u8, addrlen);
    }
    if try_packet_handle_from_fd(fd)?.is_some() {
        return Err(SyscallError::ENOTCONN);
    }
    let socket = match resolve_socket_meta_fd(fd, entry_proc, false)? {
        ResolvedSocketMeta::Unix { socket, .. } => {
            return sys_unix_getpeername_resolved(socket, addr as *mut u8, addrlen);
        }
        ResolvedSocketMeta::Inet { socket, .. } => socket,
    };

    if addr.is_null() || addrlen.is_null() {
        return Err(SyscallError::EFAULT);
    }

    // For TCP sockets, peername is only available once the connection is established
    // (or in a post-establishment closing state).
    if socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp {
        match socket.tcp_state() {
            Some(
                net::TcpState::Established
                | net::TcpState::CloseWait
                | net::TcpState::FinWait1
                | net::TcpState::FinWait2
                | net::TcpState::Closing
                | net::TcpState::LastAck
                | net::TcpState::TimeWait,
            ) => {}
            _ => return Err(SyscallError::ENOTCONN),
        }
    }

    if socket.domain == net::SocketDomain::Inet6 {
        let (rip6, rport, rscope) = socket
            .remote_v6_with_scope()
            .ok_or(SyscallError::ENOTCONN)?;
        let out = SockAddrIn6::from_addr(rip6, rport, rscope);
        write_sockaddr_in6(&out, addr as *mut u8, addrlen)?;
        return Ok(0);
    }

    let (rip, rport) = match (socket.remote_ip(), socket.remote_port()) {
        (Some(ip), Some(port)) if port != 0 => (ip, port),
        _ => return Err(SyscallError::ENOTCONN),
    };
    let out = SockAddrIn::from_addr(rip, rport);
    write_sockaddr_in(&out, addr, addrlen)?;
    Ok(0)
}

/// Both INET paths and the separate IPv4 raw handler use the same signed
/// integer ABI. A failed copy must leave the socket's flag unchanged.
#[inline]
pub(super) fn set_broadcast_opt(
    value: Result<i32, SyscallError>,
    set: impl FnOnce(bool),
) -> SyscallResult {
    set(value? != 0);
    Ok(0)
}

/// Linux validates and reads the common SOL_SOCKET int before rejecting
/// SO_SNDLOWAT. Check the signed size first, even for a null optval.
#[inline]
pub(super) fn reject_sndlowat_option(
    optlen: u32,
    read_i32: impl FnOnce() -> Result<i32, SyscallError>,
) -> SyscallResult {
    if (optlen as i32) < 4 {
        return Err(SyscallError::EINVAL);
    }
    read_i32()?;
    Err(SyscallError::ENOPROTOOPT)
}

/// Linux fixes the send low-water mark at one byte. Raw sockets need the
/// same truncated native int as INET, including an empty optval at length 0.
#[inline]
pub(super) fn get_sndlowat_option(
    user_len: usize,
    write: impl FnOnce(&[u8]) -> SyscallResult,
) -> SyscallResult {
    let bytes = 1i32.to_ne_bytes();
    write(&bytes[..user_len.min(bytes.len())])
}

/// Linux struct linger is two native-endian signed ints. Read exactly the
/// struct (even for larger optlen) before publishing either field.
pub(super) fn set_linger_option(
    linger: &net::socket::SocketLinger,
    optlen: u32,
    read: impl FnOnce(&mut [u8]) -> Result<(), SyscallError>,
) -> SyscallResult {
    let mut bytes = [0u8; 8];
    if (optlen as i32) < 4 {
        return Err(SyscallError::EINVAL);
    }
    if (optlen as usize) < bytes.len() {
        // Linux checks the common SOL_SOCKET int before the linger-specific
        // length. A fault reading that int takes precedence for lengths 4..7.
        read(&mut bytes[..4])?;
        return Err(SyscallError::EINVAL);
    }
    read(&mut bytes)?;
    let enabled = bytes[..4] != [0; 4];
    let seconds = i32::from_ne_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    linger.set(enabled, seconds);
    Ok(0)
}

/// Both INET and raw sockets report the number of bytes actually copied,
/// including a zero-length read that only updates optlen.
pub(super) fn get_linger_option(
    linger: &net::socket::SocketLinger,
    user_len: usize,
    write: impl FnOnce(&[u8]) -> SyscallResult,
) -> SyscallResult {
    let (enabled, seconds) = linger.get();
    let mut bytes = [0u8; 8];
    bytes[..4].copy_from_slice(&i32::from(enabled).to_ne_bytes());
    bytes[4..].copy_from_slice(&seconds.to_ne_bytes());
    write(&bytes[..user_len.min(bytes.len())])
}

#[inline]
fn is_fast_setsockopt_option(level: i32, optname: i32) -> bool {
    matches!(
        (level, optname),
        (
            SOL_SOCKET,
            SO_REUSEADDR
                | SO_DONTROUTE
                | SO_BROADCAST
                | SO_NO_CHECK
                | SO_REUSEPORT
                | SO_KEEPALIVE
                | SO_LINGER
                | SO_RCVLOWAT
                | SO_SNDLOWAT
                | SO_BUSY_POLL
                | SO_ZEROCOPY
                | SO_TIMESTAMP
                | SO_TIMESTAMPNS
                | SO_RCVBUF
                | SO_SNDBUF
                | SO_RCVTIMEO
                | SO_SNDTIMEO
        ) | (
            IPPROTO_TCP,
            TCP_NODELAY
                | TCP_MAXSEG
                | TCP_CORK
                | TCP_SYNCNT
                | TCP_LINGER2
                | TCP_DEFER_ACCEPT
                | TCP_WINDOW_CLAMP
                | TCP_QUICKACK
                | TCP_USER_TIMEOUT
                | TCP_FASTOPEN
                | TCP_FASTOPEN_CONNECT
        )
    )
}

/// Dispatch fast-path integer `setsockopt` options shared with hosted unit tests.
#[inline]
fn dispatch_fast_inet_setsockopt_i32(
    socket: &net::SocketState,
    level: i32,
    optname: i32,
    read_i32_opt: impl FnOnce() -> Result<i32, SyscallError>,
) -> Option<SyscallResult> {
    match (level, optname) {
        (SOL_SOCKET, SO_BUSY_POLL) => Some(read_i32_opt().and_then(|val| {
            if val < 0 {
                Err(SyscallError::EINVAL)
            } else {
                socket.set_busy_poll(val as u32);
                Ok(0)
            }
        })),
        _ => None,
    }
}

/// Dispatch capability-gated and validated standard integer `setsockopt` options
/// on the slow path (`SO_PRIORITY`, `SO_MARK`, `SO_BUSY_POLL`, `IP_TRANSPARENT`).
#[inline]
fn dispatch_slow_inet_setsockopt_validated_i32(
    socket: &net::SocketState,
    level: i32,
    optname: i32,
    read_i32_opt: impl FnOnce() -> Result<i32, SyscallError>,
) -> Option<SyscallResult> {
    match (level, optname) {
        (SOL_SOCKET, SO_PRIORITY) => Some((|| {
            let val = read_i32_opt()?;
            if !(0..=6).contains(&val) && !crate::net_namespace::current_has_net_admin() {
                return Err(SyscallError::EPERM);
            }
            socket.set_priority(val);
            Ok(0)
        })()),
        (SOL_SOCKET, SO_MARK) => Some((|| {
            let val = read_i32_opt()?;
            if !crate::net_namespace::current_has_net_admin()
                && !crate::net_namespace::current_has_net_raw()
            {
                return Err(SyscallError::EPERM);
            }
            socket.set_mark(val as u32);
            Ok(0)
        })()),
        (SOL_SOCKET, SO_BUSY_POLL) => Some((|| {
            let val = read_i32_opt()?;
            if val < 0 {
                return Err(SyscallError::EINVAL);
            }
            socket.set_busy_poll(val as u32);
            Ok(0)
        })()),
        (IPPROTO_IP, IP_TRANSPARENT) => Some((|| {
            let val = read_i32_opt()?;
            if val != 0
                && !crate::net_namespace::current_has_net_admin()
                && !crate::net_namespace::current_has_net_raw()
            {
                return Err(SyscallError::EPERM);
            }
            socket.set_ip_transparent(val != 0);
            Ok(0)
        })()),
        _ => None,
    }
}

/// Fast Tier-1 `setsockopt(2)` for Inet sockets (`SOL_SOCKET` / `IPPROTO_TCP`
/// common options) when LSM is in permissive no-op mode. Resolves the `SocketFile`
/// and validates its capability in a single `with_files_and_cap_ptrs_locked` pass,
/// avoiding the multi-lock Netlink/Packet/Vsock probes on the hot path.
/// Returns `None` to fall back to `sys_setsockopt` for non-Inet sockets, active
/// LSM mediation, or uncommon options.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_setsockopt_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    net_ns_id: cap::NamespaceId,
    fd: i32,
    level: i32,
    optname: i32,
    optval: *const u8,
    optlen: u32,
) -> Option<SyscallResult> {
    if files_ptr == 0 || cap_ptr == 0 || fd < 0 || !lsm::is_permissive_noop() {
        return None;
    }
    if !is_fast_setsockopt_option(level, optname) {
        return None;
    }

    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let Some(fd_obj) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            let any = fd_obj.as_any();
            let Some(sock_file) = any.downcast_ref::<SocketFile>() else {
                return None;
            };
            let cap_id = sock_file.cap_id_val();
            let socket_id = sock_file.socket_id;
            let cap_ok = cap_table
                .with_entry(cap_id, |entry| match &entry.object {
                    cap::CapObject::Socket(ref h) if h.socket_id == socket_id => Ok(()),
                    _ => Err(SyscallError::ENOTSOCK),
                })
                .map_err(cap_error_to_syscall);
            match cap_ok {
                Ok(Ok(())) => Some(Ok(socket_id)),
                Ok(Err(e)) | Err(e) => Some(Err(e)),
            }
        })
    }?;
    let socket_id = match resolved {
        Ok(id) => id,
        Err(e) => return Some(Err(e)),
    };
    let Some(socket) = net::socket_table().get(socket_id) else {
        return Some(Err(SyscallError::EBADF));
    };
    if socket.net_ns_id != net_ns_id {
        return Some(Err(SyscallError::EACCES));
    }
    if (optlen as i32) < 0 {
        return Some(Err(SyscallError::EINVAL));
    }

    let read_i32_opt = || -> Result<i32, SyscallError> {
        if optval.is_null() {
            return Err(SyscallError::EFAULT);
        }
        if optlen < 4 {
            return Err(SyscallError::EINVAL);
        }
        let mut bytes = [0u8; 4];
        crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut bytes, optval)
            .map_err(|_| SyscallError::EFAULT)?;
        Ok(i32::from_ne_bytes(bytes))
    };

    let read_timeval_us = || -> Result<u64, SyscallError> {
        if optval.is_null() {
            return Err(SyscallError::EFAULT);
        }
        if optlen < 16 {
            return Err(SyscallError::EINVAL);
        }
        let mut bytes = [0u8; 16];
        crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut bytes, optval)
            .map_err(|_| SyscallError::EFAULT)?;
        let tv_sec = i64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let tv_usec = i64::from_ne_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        if tv_sec < 0 || !(0..1_000_000).contains(&tv_usec) {
            return Err(SyscallError::EINVAL);
        }
        Ok((tv_sec as u64)
            .saturating_mul(1_000_000)
            .saturating_add(tv_usec as u64))
    };

    let res = match (level, optname) {
        (SOL_SOCKET, SO_DONTROUTE) => read_i32_opt().map(|val| {
            socket.set_dontroute(val != 0);
            0
        }),
        (SOL_SOCKET, SO_BROADCAST) => {
            set_broadcast_opt(read_i32_opt(), |enabled| socket.set_broadcast(enabled))
        }
        (SOL_SOCKET, SO_NO_CHECK) => read_i32_opt().map(|val| {
            socket.set_no_check(val != 0);
            0
        }),
        (SOL_SOCKET, SO_REUSEADDR) => read_i32_opt().map(|val| {
            socket.set_reuseaddr(val != 0);
            0
        }),
        (SOL_SOCKET, SO_REUSEPORT) => read_i32_opt().map(|val| {
            socket.set_reuseport(val != 0);
            0
        }),
        (SOL_SOCKET, SO_RCVLOWAT) => read_i32_opt().map(|val| {
            socket.set_rcvlowat(val);
            0
        }),
        (SOL_SOCKET, SO_SNDLOWAT) => reject_sndlowat_option(optlen, read_i32_opt),
        (SOL_SOCKET, SO_BUSY_POLL) => {
            dispatch_fast_inet_setsockopt_i32(&socket, level, optname, read_i32_opt)
                .unwrap_or(Err(SyscallError::ENOPROTOOPT))
        }
        (SOL_SOCKET, SO_LINGER) => set_linger_option(socket.linger(), optlen, |bytes| {
            crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, bytes, optval)
                .map_err(|_| SyscallError::EFAULT)
        }),
        (SOL_SOCKET, SO_KEEPALIVE) => read_i32_opt().map(|val| {
            socket.set_keepalive(val != 0);
            0
        }),
        (SOL_SOCKET, SO_ZEROCOPY) => {
            let is_tcp =
                socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp;
            let is_udp =
                socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp;
            if !is_tcp && !is_udp {
                Err(SyscallError::EOPNOTSUPP)
            } else {
                read_i32_opt().map(|val| {
                    socket.set_zerocopy(val != 0);
                    0
                })
            }
        }
        (SOL_SOCKET, SO_TIMESTAMP) => read_i32_opt().map(|val| {
            socket.set_so_timestamp(val != 0);
            0
        }),
        (SOL_SOCKET, SO_TIMESTAMPNS) => read_i32_opt().map(|val| {
            socket.set_so_timestampns(val != 0);
            0
        }),
        (SOL_SOCKET, SO_RCVBUF) => read_i32_opt().map(|val| {
            socket.set_rcvbuf(if val < 0 { 0u32 } else { val as u32 });
            0
        }),
        (SOL_SOCKET, SO_SNDBUF) => read_i32_opt().map(|val| {
            socket.set_sndbuf(if val < 0 { 0u32 } else { val as u32 });
            0
        }),
        (SOL_SOCKET, SO_RCVTIMEO) => read_timeval_us().map(|us| {
            socket.set_rcvtimeo_us(us);
            0
        }),
        (SOL_SOCKET, SO_SNDTIMEO) => read_timeval_us().map(|us| {
            socket.set_sndtimeo_us(us);
            0
        }),
        (IPPROTO_TCP, _) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                Err(SyscallError::ENOPROTOOPT)
            } else {
                match optname {
                    TCP_NODELAY => read_i32_opt().map(|val| {
                        socket.set_nodelay(val != 0);
                        0
                    }),
                    TCP_MAXSEG => read_i32_opt().and_then(|val| {
                        if !(88..=65535).contains(&val) {
                            Err(SyscallError::EINVAL)
                        } else {
                            socket.set_tcp_user_mss(val as u32);
                            Ok(0)
                        }
                    }),
                    TCP_CORK => read_i32_opt().map(|val| {
                        socket.set_tcp_cork(val != 0);
                        0
                    }),
                    TCP_KEEPIDLE => read_i32_opt().and_then(|val| {
                        if !(1..=32767).contains(&val) {
                            Err(SyscallError::EINVAL)
                        } else {
                            socket.set_tcp_keepidle(val as u32);
                            Ok(0)
                        }
                    }),
                    TCP_KEEPINTVL => read_i32_opt().and_then(|val| {
                        if !(1..=32767).contains(&val) {
                            Err(SyscallError::EINVAL)
                        } else {
                            socket.set_tcp_keepintvl(val as u32);
                            Ok(0)
                        }
                    }),
                    TCP_KEEPCNT => read_i32_opt().and_then(|val| {
                        if !(1..=127).contains(&val) {
                            Err(SyscallError::EINVAL)
                        } else {
                            socket.set_tcp_keepcnt(val as u8);
                            Ok(0)
                        }
                    }),
                    TCP_SYNCNT => read_i32_opt().and_then(|val| {
                        if !(1..=127).contains(&val) {
                            Err(SyscallError::EINVAL)
                        } else {
                            socket.set_tcp_syncnt(val as u8);
                            Ok(0)
                        }
                    }),
                    TCP_LINGER2 => read_i32_opt().map(|val| {
                        let clamped = if val < 0 { -1 } else { val.min(120) };
                        socket.set_tcp_linger2(clamped);
                        0
                    }),
                    TCP_DEFER_ACCEPT => read_i32_opt().map(|val| {
                        socket.set_tcp_defer_accept(if val < 0 { 0 } else { val as u32 });
                        0
                    }),
                    TCP_WINDOW_CLAMP => read_i32_opt().and_then(|val| {
                        if val < 0 {
                            Err(SyscallError::EINVAL)
                        } else {
                            socket.set_tcp_window_clamp(val as u32);
                            Ok(0)
                        }
                    }),
                    TCP_QUICKACK => read_i32_opt().map(|val| {
                        socket.set_tcp_quickack(val != 0);
                        0
                    }),
                    TCP_USER_TIMEOUT => read_i32_opt().and_then(|val| {
                        if val < 0 {
                            Err(SyscallError::EINVAL)
                        } else {
                            socket.set_tcp_user_timeout(val as u32);
                            Ok(0)
                        }
                    }),
                    TCP_FASTOPEN => read_i32_opt().and_then(|val| {
                        if val < 0 {
                            Err(SyscallError::EINVAL)
                        } else {
                            socket.set_tcp_fastopen_qlen(val as u32);
                            Ok(0)
                        }
                    }),
                    TCP_FASTOPEN_CONNECT => read_i32_opt().map(|val| {
                        socket.set_tcp_fastopen_connect(val != 0);
                        0
                    }),
                    _ => return None,
                }
            }
        }
        _ => return None,
    };
    Some(res)
}

/// sys_setsockopt - Set options on a socket (syscall 54).
///
/// Mediated by `lsm::hook_net_setsockopt`. Supports:
/// - `SOL_SOCKET`: `SO_REUSEADDR`, `SO_BROADCAST`, `SO_KEEPALIVE`, `SO_RCVBUF`, `SO_SNDBUF`,
///   `SO_RCVTIMEO`, `SO_SNDTIMEO`, `SO_LINGER`
/// - `IPPROTO_TCP`: `TCP_NODELAY` (TCP sockets only)
/// - `IPPROTO_IP`: `IP_TTL` (1..=255, or -1 to reset to default 64)
/// Returns `ENOPROTOOPT` for unsupported or read-only (`SO_TYPE`/`SO_ERROR`/`SO_SNDLOWAT`) options.
pub(super) fn sys_setsockopt(
    fd: i32,
    level: i32,
    optname: i32,
    optval: *const u8,
    optlen: u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    if let Some((cap_id, netlink_id, _)) = try_netlink_handle_from_fd(fd)? {
        let (_entry, sock) = resolve_netlink_socket(cap_id, netlink_id)?;
        return sys_netlink_setsockopt(cap_id, sock, level, optname, optval, optlen);
    }
    if let Some((cap_id, packet_id, _)) = try_packet_handle_from_fd(fd)? {
        let (_entry, sock) = resolve_packet_socket(cap_id, packet_id)?;
        return sys_packet_setsockopt(cap_id, sock, level, optname, optval, optlen);
    }
    let (cap_id, socket, lsm_ctx) = match resolve_socket_meta_fd(fd, entry_proc, true)? {
        ResolvedSocketMeta::Unix {
            cap_id,
            socket,
            lsm_ctx,
        } => {
            return sys_unix_setsockopt_resolved(
                cap_id, socket, lsm_ctx, level, optname, optval, optlen,
            );
        }
        ResolvedSocketMeta::Inet {
            cap_id,
            socket,
            lsm_ctx,
        } => (cap_id, socket, lsm_ctx),
    };

    // Mandatory LSM mediation for every setsockopt call (skipped only when LSM
    // is in permissive no-op mode).
    if !lsm::is_permissive_noop() {
        let proc_ctx = match lsm_ctx {
            Some(ctx) => ctx,
            None => lsm_current_process_ctx().ok_or(SyscallError::ESRCH)?,
        };
        let mut net_ctx = net::socket_table().ctx_from_socket(&socket);
        net_ctx.cap = Some(cap_id);
        lsm::hook_net_setsockopt(&proc_ctx, &net_ctx, level, optname)
            .map_err(lsm_error_to_syscall)?;
    }

    if (optlen as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }

    let read_i32_opt = || -> Result<i32, SyscallError> {
        if optval.is_null() {
            return Err(SyscallError::EFAULT);
        }
        if optlen < 4 {
            return Err(SyscallError::EINVAL);
        }
        validate_user_ptr(optval, 4)?;
        let mut bytes = [0u8; 4];
        copy_from_user(&mut bytes, optval)?;
        Ok(i32::from_ne_bytes(bytes))
    };

    let read_timeval_us = || -> Result<u64, SyscallError> {
        if optval.is_null() {
            return Err(SyscallError::EFAULT);
        }
        if optlen < 16 {
            return Err(SyscallError::EINVAL);
        }
        validate_user_ptr(optval, 16)?;
        let mut bytes = [0u8; 16];
        copy_from_user(&mut bytes, optval)?;
        let tv_sec = i64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let tv_usec = i64::from_ne_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        if tv_sec < 0 || !(0..1_000_000).contains(&tv_usec) {
            return Err(SyscallError::EINVAL);
        }
        Ok((tv_sec as u64)
            .saturating_mul(1_000_000)
            .saturating_add(tv_usec as u64))
    };

    match (level, optname) {
        (SOL_SOCKET, SO_DONTROUTE) => {
            let val = read_i32_opt()?;
            socket.set_dontroute(val != 0);
            Ok(0)
        }
        (SOL_SOCKET, SO_BROADCAST) => {
            set_broadcast_opt(read_i32_opt(), |enabled| socket.set_broadcast(enabled))
        }
        (SOL_SOCKET, SO_NO_CHECK) => {
            let val = read_i32_opt()?;
            socket.set_no_check(val != 0);
            Ok(0)
        }
        (SOL_SOCKET, SO_PRIORITY) => {
            dispatch_slow_inet_setsockopt_validated_i32(&socket, level, optname, read_i32_opt)
                .unwrap_or(Err(SyscallError::ENOPROTOOPT))
        }
        (SOL_SOCKET, SO_REUSEADDR) => {
            let val = read_i32_opt()?;
            socket.set_reuseaddr(val != 0);
            Ok(0)
        }
        (SOL_SOCKET, SO_REUSEPORT) => {
            let val = read_i32_opt()?;
            socket.set_reuseport(val != 0);
            Ok(0)
        }
        (SOL_SOCKET, SO_RCVLOWAT) => {
            let val = read_i32_opt()?;
            socket.set_rcvlowat(val);
            Ok(0)
        }
        (SOL_SOCKET, SO_SNDLOWAT) => reject_sndlowat_option(optlen, read_i32_opt),
        (SOL_SOCKET, SO_MARK) => {
            dispatch_slow_inet_setsockopt_validated_i32(&socket, level, optname, read_i32_opt)
                .unwrap_or(Err(SyscallError::ENOPROTOOPT))
        }
        (SOL_SOCKET, SO_BUSY_POLL) => {
            dispatch_slow_inet_setsockopt_validated_i32(&socket, level, optname, read_i32_opt)
                .unwrap_or(Err(SyscallError::ENOPROTOOPT))
        }
        (SOL_SOCKET, SO_LINGER) => set_linger_option(socket.linger(), optlen, |bytes| {
            copy_from_user(bytes, optval)
        }),
        (SOL_SOCKET, SO_KEEPALIVE) => {
            let val = read_i32_opt()?;
            socket.set_keepalive(val != 0);
            Ok(0)
        }
        (SOL_SOCKET, SO_ZEROCOPY) => {
            let is_tcp =
                socket.ty == net::SocketType::Stream && socket.proto == net::SocketProtocol::Tcp;
            let is_udp =
                socket.ty == net::SocketType::Dgram && socket.proto == net::SocketProtocol::Udp;
            if !is_tcp && !is_udp {
                return Err(SyscallError::EOPNOTSUPP);
            }
            let val = read_i32_opt()?;
            socket.set_zerocopy(val != 0);
            Ok(0)
        }
        (SOL_SOCKET, SO_TIMESTAMP) => {
            let val = read_i32_opt()?;
            socket.set_so_timestamp(val != 0);
            Ok(0)
        }
        (SOL_SOCKET, SO_TIMESTAMPNS) => {
            let val = read_i32_opt()?;
            socket.set_so_timestampns(val != 0);
            Ok(0)
        }
        (SOL_SOCKET, SO_RCVBUF) => {
            let val = read_i32_opt()?;
            let size = if val < 0 { 0u32 } else { val as u32 };
            socket.set_rcvbuf(size);
            Ok(0)
        }
        (SOL_SOCKET, SO_SNDBUF) => {
            let val = read_i32_opt()?;
            let size = if val < 0 { 0u32 } else { val as u32 };
            socket.set_sndbuf(size);
            Ok(0)
        }
        (SOL_SOCKET, SO_RCVTIMEO) => {
            let us = read_timeval_us()?;
            socket.set_rcvtimeo_us(us);
            Ok(0)
        }
        (SOL_SOCKET, SO_SNDTIMEO) => {
            let us = read_timeval_us()?;
            socket.set_sndtimeo_us(us);
            Ok(0)
        }
        (SOL_SOCKET, SO_ATTACH_BPF) => {
            let prog_fd = read_i32_opt()?;
            let filter = uring_security::build_socket_bpf_filter_from_fd(prog_fd)?;
            socket.set_bpf_filter(filter);
            Ok(0)
        }
        (SOL_SOCKET, SO_ATTACH_FILTER) => {
            let filter = uring_security::build_socket_cbpf_filter_from_user(optval, optlen)?;
            socket.set_bpf_filter(filter);
            Ok(0)
        }
        (SOL_SOCKET, SO_DETACH_BPF) => {
            if socket.detach_bpf_filter() {
                Ok(0)
            } else {
                Err(SyscallError::ENOENT)
            }
        }
        (SOL_SOCKET, SO_BINDTODEVICE) => {
            // Linux `sock_bindtodevice` checks CAP_NET_RAW before inspecting optval.
            if !crate::net_namespace::current_has_net_raw() {
                return Err(SyscallError::EPERM);
            }
            if optlen == 0 {
                return apply_so_bindtodevice_bytes(&socket, b"");
            }
            if optval.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let copy_len = core::cmp::min(optlen as usize, 16);
            validate_user_ptr(optval, copy_len)?;
            let mut raw = [0u8; 16];
            copy_from_user(&mut raw[..copy_len], optval)?;
            apply_so_bindtodevice_bytes(&socket, &raw[..copy_len])
        }
        (IPPROTO_TCP, TCP_NODELAY) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_nodelay(val != 0);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_MAXSEG) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if !(88..=65535).contains(&val) {
                return Err(SyscallError::EINVAL);
            }
            socket.set_tcp_user_mss(val as u32);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_CORK) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_tcp_cork(val != 0);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_KEEPIDLE) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if !(1..=32767).contains(&val) {
                return Err(SyscallError::EINVAL);
            }
            socket.set_tcp_keepidle(val as u32);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_KEEPINTVL) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if !(1..=32767).contains(&val) {
                return Err(SyscallError::EINVAL);
            }
            socket.set_tcp_keepintvl(val as u32);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_KEEPCNT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if !(1..=127).contains(&val) {
                return Err(SyscallError::EINVAL);
            }
            socket.set_tcp_keepcnt(val as u8);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_SYNCNT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if !(1..=127).contains(&val) {
                return Err(SyscallError::EINVAL);
            }
            socket.set_tcp_syncnt(val as u8);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_LINGER2) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            let clamped = if val < 0 { -1 } else { val.min(120) };
            socket.set_tcp_linger2(clamped);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_DEFER_ACCEPT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_tcp_defer_accept(if val < 0 { 0 } else { val as u32 });
            Ok(0)
        }
        (IPPROTO_TCP, TCP_WINDOW_CLAMP) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if val < 0 {
                return Err(SyscallError::EINVAL);
            }
            socket.set_tcp_window_clamp(val as u32);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_QUICKACK) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_tcp_quickack(val != 0);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_USER_TIMEOUT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if val < 0 {
                return Err(SyscallError::EINVAL);
            }
            socket.set_tcp_user_timeout(val as u32);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_CONGESTION) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            if optlen == 0 {
                return Err(SyscallError::EINVAL);
            }
            let copy_len = core::cmp::min(optlen as usize, net::TCP_CA_NAME_MAX);
            validate_user_ptr(optval, copy_len)?;
            let mut raw = [0u8; net::TCP_CA_NAME_MAX];
            copy_from_user(&mut raw[..copy_len], optval)?;
            let nul_pos = raw[..copy_len]
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(copy_len);
            let name = core::str::from_utf8(&raw[..nul_pos]).map_err(|_| SyscallError::ENOENT)?;
            let algo = net::TcpCongestionAlgorithm::from_name(name).ok_or(SyscallError::ENOENT)?;
            socket.set_tcp_congestion(algo);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_FASTOPEN) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if val < 0 {
                return Err(SyscallError::EINVAL);
            }
            socket.set_tcp_fastopen_qlen(val as u32);
            Ok(0)
        }
        (IPPROTO_TCP, TCP_FASTOPEN_CONNECT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_tcp_fastopen_connect(val != 0);
            Ok(0)
        }
        (IPPROTO_IP, IP_TOS) => {
            let val = if optlen == 0 {
                0u8
            } else if optlen < 4 {
                if optval.is_null() {
                    return Err(SyscallError::EFAULT);
                }
                validate_user_ptr(optval, 1)?;
                let mut b = [0u8; 1];
                copy_from_user(&mut b, optval)?;
                b[0]
            } else {
                read_i32_opt()? as u8
            };
            socket.set_ip_tos(val);
            Ok(0)
        }
        (IPPROTO_IP, IP_TTL) => {
            let val = read_i32_opt()?;
            if val == -1 {
                socket.set_ip_ttl(net::DEFAULT_IP_TTL);
            } else if (1..=255).contains(&val) {
                socket.set_ip_ttl(val as u8);
            } else {
                return Err(SyscallError::EINVAL);
            }
            Ok(0)
        }
        (IPPROTO_IP, IP_PKTINFO) => {
            let val = read_i32_opt()?;
            socket.set_ip_pktinfo(val != 0);
            Ok(0)
        }
        (IPPROTO_IP, IP_RECVTTL) => {
            let val = read_i32_opt()?;
            socket.set_ip_recvttl(val != 0);
            Ok(0)
        }
        (IPPROTO_IP, IP_RECVTOS) => {
            let val = read_i32_opt()?;
            socket.set_ip_recvtos(val != 0);
            Ok(0)
        }
        (IPPROTO_IP, IP_RECVERR) => {
            let val = read_i32_opt()?;
            socket.set_ip_recverr(val != 0);
            Ok(0)
        }
        (IPPROTO_IP, IP_FREEBIND) => {
            let val = if optlen == 0 {
                return Err(SyscallError::EINVAL);
            } else if optlen < 4 {
                if optval.is_null() {
                    return Err(SyscallError::EFAULT);
                }
                validate_user_ptr(optval, 1)?;
                let mut b = [0u8; 1];
                copy_from_user(&mut b, optval)?;
                i32::from(b[0])
            } else {
                read_i32_opt()?
            };
            socket.set_ip_freebind(val != 0);
            Ok(0)
        }
        (IPPROTO_IP, IP_TRANSPARENT) => {
            dispatch_slow_inet_setsockopt_validated_i32(&socket, level, optname, || {
                if optlen == 0 {
                    return Err(SyscallError::EINVAL);
                } else if optlen < 4 {
                    if optval.is_null() {
                        return Err(SyscallError::EFAULT);
                    }
                    validate_user_ptr(optval, 1)?;
                    let mut b = [0u8; 1];
                    copy_from_user(&mut b, optval)?;
                    Ok(i32::from(b[0]))
                } else {
                    read_i32_opt()
                }
            })
            .unwrap_or(Err(SyscallError::ENOPROTOOPT))
        }
        (IPPROTO_IP, IP_MULTICAST_IF) => {
            let ns_id = socket.net_ns_id.0;
            if optlen == 0 {
                socket.set_multicast_if(net::Ipv4Addr::UNSPECIFIED);
                return Ok(0);
            }
            let target_ip = if optlen >= 12 {
                // struct ip_mreqn { imr_multiaddr(4), imr_address(4), imr_ifindex(4) }
                validate_user_ptr(optval, 12)?;
                let mut mreqn = [0u8; 12];
                copy_from_user(&mut mreqn, optval)?;
                let raw_idx = i32::from_ne_bytes([mreqn[8], mreqn[9], mreqn[10], mreqn[11]]);
                if raw_idx < 0 {
                    return Err(SyscallError::EINVAL);
                }
                if raw_idx > 0 {
                    resolve_ifindex_primary_ip_in_ns(ns_id, raw_idx as u32)?
                } else {
                    let ip = net::Ipv4Addr([mreqn[4], mreqn[5], mreqn[6], mreqn[7]]);
                    if !ip.is_unspecified() && resolve_local_ip_ifindex_in_ns(ns_id, ip).is_none() {
                        return Err(SyscallError::EADDRNOTAVAIL);
                    }
                    ip
                }
            } else if optlen >= 8 {
                // struct ip_mreq { imr_multiaddr(4), imr_interface(4) }
                validate_user_ptr(optval, 8)?;
                let mut mreq = [0u8; 8];
                copy_from_user(&mut mreq, optval)?;
                let ip = net::Ipv4Addr([mreq[4], mreq[5], mreq[6], mreq[7]]);
                if !ip.is_unspecified() && resolve_local_ip_ifindex_in_ns(ns_id, ip).is_none() {
                    return Err(SyscallError::EADDRNOTAVAIL);
                }
                ip
            } else if optlen >= 4 {
                // struct in_addr (4 bytes)
                validate_user_ptr(optval, 4)?;
                let mut ip_bytes = [0u8; 4];
                copy_from_user(&mut ip_bytes, optval)?;
                let ip = net::Ipv4Addr(ip_bytes);
                if !ip.is_unspecified() && resolve_local_ip_ifindex_in_ns(ns_id, ip).is_none() {
                    return Err(SyscallError::EADDRNOTAVAIL);
                }
                ip
            } else {
                return Err(SyscallError::EINVAL);
            };
            socket.set_multicast_if(target_ip);
            Ok(0)
        }
        (IPPROTO_IP, IP_MULTICAST_TTL) => {
            let val = if optlen == 1 {
                validate_user_ptr(optval, 1)?;
                let mut b = [0u8; 1];
                copy_from_user(&mut b, optval)?;
                b[0] as i32
            } else {
                read_i32_opt()?
            };
            if val == -1 {
                socket.set_multicast_ttl(net::DEFAULT_IP_MULTICAST_TTL);
            } else if (0..=255).contains(&val) {
                socket.set_multicast_ttl(val as u8);
            } else {
                return Err(SyscallError::EINVAL);
            }
            Ok(0)
        }
        (IPPROTO_IP, IP_MULTICAST_LOOP) => {
            let val = if optlen == 1 {
                validate_user_ptr(optval, 1)?;
                let mut b = [0u8; 1];
                copy_from_user(&mut b, optval)?;
                b[0] as i32
            } else {
                read_i32_opt()?
            };
            socket.set_multicast_loop(val != 0);
            Ok(0)
        }
        // No legacy iptables backend. Reject before checking CAP_NET_ADMIN or reading optval.
        (IPPROTO_IP, IPT_SO_SET_REPLACE | IPT_SO_SET_ADD_COUNTERS) => {
            Err(SyscallError::ENOPROTOOPT)
        }
        (IPPROTO_IP, IP_ADD_MEMBERSHIP | IP_DROP_MEMBERSHIP) => {
            // struct ip_mreq (8 bytes) or struct ip_mreqn (12 bytes)
            if optlen < 8 {
                return Err(SyscallError::EINVAL);
            }
            let read_len = if optlen >= 12 { 12usize } else { 8usize };
            validate_user_ptr(optval, read_len)?;
            let mut raw = [0u8; 12];
            copy_from_user(&mut raw[..read_len], optval)?;
            let group = net::Ipv4Addr([raw[0], raw[1], raw[2], raw[3]]);
            let imr_if_ip = net::Ipv4Addr([raw[4], raw[5], raw[6], raw[7]]);
            let ns_id = socket.net_ns_id.0;
            let raw_ifindex = if read_len >= 12 {
                let raw_idx = i32::from_ne_bytes([raw[8], raw[9], raw[10], raw[11]]);
                if raw_idx < 0 {
                    return Err(SyscallError::EINVAL);
                }
                raw_idx as u32
            } else {
                0
            };
            if optname == IP_ADD_MEMBERSHIP {
                // Canonicalize to a live existing interface in `ns_id` on join
                // so bogus ifindexes cannot exhaust the namespace multicast
                // table and `ip_mreq`/`ip_mreqn` share one canonical refcount key.
                let ifindex = if raw_ifindex > 0 {
                    let primary_ip = resolve_ifindex_primary_ip_in_ns(ns_id, raw_ifindex)?;
                    if raw_ifindex == net::IFINDEX_ETH0 && primary_ip.is_unspecified() {
                        return Err(SyscallError::EADDRNOTAVAIL);
                    }
                    raw_ifindex
                } else {
                    resolve_local_ip_ifindex_in_ns(ns_id, imr_if_ip).ok_or(SyscallError::ENODEV)?
                };
                let first_join =
                    socket
                        .join_multicast_group(group, ifindex)
                        .map_err(|e| match e {
                            net::SocketError::InvalidState => SyscallError::EINVAL,
                            net::SocketError::PortInUse => SyscallError::EADDRINUSE,
                            net::SocketError::NoMemory => SyscallError::ENOBUFS,
                            other => socket_error_to_syscall(other),
                        })?;
                if first_join {
                    net::transmit_igmp_v2(ns_id, group, false);
                }
            } else {
                // Preserve default-interface selection on `0.0.0.0` drops first
                // (matching Linux `ip_mc_leave_group` when both `lo` and `eth0`
                // hold memberships), falling back to wildcard `0` if the
                // originally joined link has disappeared; explicit `imr_ifindex`
                // drops always match the socket's stored membership directly.
                let map_leave_err = |e: net::SocketError| match e {
                    net::SocketError::InvalidState => SyscallError::EINVAL,
                    net::SocketError::NotFound => SyscallError::EADDRNOTAVAIL,
                    other => socket_error_to_syscall(other),
                };
                let last_leave = if raw_ifindex > 0 {
                    socket
                        .leave_multicast_group(group, raw_ifindex)
                        .map_err(map_leave_err)?
                } else if imr_if_ip.is_unspecified() {
                    let default_if = resolve_local_ip_ifindex_in_ns(ns_id, imr_if_ip).unwrap_or(0);
                    match socket.leave_multicast_group(group, default_if) {
                        Ok(last) => last,
                        Err(net::SocketError::NotFound) => match default_if {
                            net::IFINDEX_LO => socket
                                .leave_multicast_group(group, net::IFINDEX_ETH0)
                                .map_err(map_leave_err)?,
                            net::IFINDEX_ETH0 => socket
                                .leave_multicast_group(group, net::IFINDEX_LO)
                                .map_err(map_leave_err)?,
                            _ => return Err(SyscallError::EADDRNOTAVAIL),
                        },
                        Err(e) => return Err(map_leave_err(e)),
                    }
                } else {
                    let ifindex = resolve_local_ip_ifindex_in_ns(ns_id, imr_if_ip)
                        .ok_or(SyscallError::ENODEV)?;
                    socket
                        .leave_multicast_group(group, ifindex)
                        .map_err(map_leave_err)?
                };
                if last_leave {
                    net::transmit_igmp_v2(ns_id, group, true);
                }
            }
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_V6ONLY) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            net::socket_table()
                .set_ipv6_v6only(&socket, val != 0)
                .map_err(|e| match e {
                    net::SocketError::InvalidState => SyscallError::EINVAL,
                    net::SocketError::InvalidDomain => SyscallError::ENOPROTOOPT,
                    other => socket_error_to_syscall(other),
                })?;
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_UNICAST_HOPS) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if val == -1 {
                socket.set_ipv6_unicast_hops(net::DEFAULT_IPV6_HOP_LIMIT);
            } else if (1..=255).contains(&val) {
                socket.set_ipv6_unicast_hops(val as u8);
            } else {
                return Err(SyscallError::EINVAL);
            }
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_TCLASS) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if val == -1 {
                socket.set_ipv6_tclass(0);
            } else if (0..=255).contains(&val) {
                socket.set_ipv6_tclass(val as u8);
            } else {
                return Err(SyscallError::EINVAL);
            }
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_RECVPKTINFO) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_ipv6_recvpktinfo(val != 0);
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_RECVHOPLIMIT) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_ipv6_recvhoplimit(val != 0);
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_RECVTCLASS) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_ipv6_recvtclass(val != 0);
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_RECVERR) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_ipv6_recverr(val != 0);
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_MULTICAST_IF) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if val < 0 {
                return Err(SyscallError::EINVAL);
            }
            if val > 0 {
                let _ = resolve_ifindex_primary_ip_in_ns(socket.net_ns_id.0, val as u32)?;
            }
            socket
                .try_set_ipv6_multicast_if(val as u32)
                .map_err(socket_error_to_syscall)?;
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_MULTICAST_HOPS) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if val == -1 {
                socket.set_ipv6_multicast_hops(net::DEFAULT_IPV6_MULTICAST_HOPS);
            } else if (0..=255).contains(&val) {
                socket.set_ipv6_multicast_hops(val as u8);
            } else {
                return Err(SyscallError::EINVAL);
            }
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_MULTICAST_LOOP) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            socket.set_ipv6_multicast_loop(val != 0);
            Ok(0)
        }
        (IPPROTO_IPV6, IPV6_ADD_MEMBERSHIP | IPV6_DROP_MEMBERSHIP) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            // struct ipv6_mreq { struct in6_addr ipv6mr_multiaddr (16); unsigned int ipv6mr_interface (4); }
            if optlen < 20 {
                return Err(SyscallError::EINVAL);
            }
            validate_user_ptr(optval, 20)?;
            let mut raw = [0u8; 20];
            copy_from_user(&mut raw, optval)?;
            let mut g_bytes = [0u8; 16];
            g_bytes.copy_from_slice(&raw[0..16]);
            let group = net::Ipv6Addr(g_bytes);
            let raw_ifindex = u32::from_ne_bytes([raw[16], raw[17], raw[18], raw[19]]);
            let ns_id = socket.net_ns_id.0;
            if optname == IPV6_ADD_MEMBERSHIP {
                let ifindex = if raw_ifindex > 0 {
                    let primary_ip = resolve_ifindex_primary_ip_in_ns(ns_id, raw_ifindex)?;
                    if raw_ifindex == net::IFINDEX_ETH0 && primary_ip.is_unspecified() {
                        return Err(SyscallError::EADDRNOTAVAIL);
                    }
                    raw_ifindex
                } else {
                    0
                };
                let (first_join, eff_if, link_gen) = socket
                    .join_ipv6_multicast_group(group, ifindex)
                    .map_err(|e| match e {
                        net::SocketError::InvalidState => SyscallError::EINVAL,
                        net::SocketError::PortInUse => SyscallError::EADDRINUSE,
                        net::SocketError::NoMemory => SyscallError::ENOBUFS,
                        other => socket_error_to_syscall(other),
                    })?;
                if first_join {
                    net::transmit_mld_report_gen(ns_id, eff_if, link_gen, group, false);
                }
            } else {
                // Match stored membership even if `raw_ifindex` disappeared
                // (e.g. physical NIC moved out or virtual link deleted).
                let (last_leave, eff_if, link_gen) = socket
                    .leave_ipv6_multicast_group(group, raw_ifindex)
                    .map_err(|e| match e {
                        net::SocketError::InvalidState => SyscallError::EINVAL,
                        net::SocketError::NotFound => SyscallError::EADDRNOTAVAIL,
                        other => socket_error_to_syscall(other),
                    })?;
                if last_leave {
                    net::transmit_mld_report_gen(ns_id, eff_if, link_gen, group, true);
                }
            }
            Ok(0)
        }
        (SOL_UDP, UDP_SEGMENT) => {
            // SOL_UDP (17) / UDP_SEGMENT (103): Linux UDP GSO segment size (0..=65535).
            if socket.proto != net::SocketProtocol::Udp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let val = read_i32_opt()?;
            if !(0..=u16::MAX as i32).contains(&val) {
                return Err(SyscallError::EINVAL);
            }
            socket.set_udp_gso_size(val as u16);
            Ok(0)
        }
        _ => Err(SyscallError::ENOPROTOOPT),
    }
}

#[inline]
fn is_fast_getsockopt_option(level: i32, optname: i32) -> bool {
    matches!(
        (level, optname),
        (
            SOL_SOCKET,
            SO_REUSEADDR
                | SO_DONTROUTE
                | SO_BROADCAST
                | SO_NO_CHECK
                | SO_PRIORITY
                | SO_REUSEPORT
                | SO_KEEPALIVE
                | SO_LINGER
                | SO_RCVLOWAT
                | SO_SNDLOWAT
                | SO_MARK
                | SO_BUSY_POLL
                | SO_ZEROCOPY
                | SO_TIMESTAMP
                | SO_TIMESTAMPNS
                | SO_RCVBUF
                | SO_SNDBUF
                | SO_TYPE
                | SO_ACCEPTCONN
                | SO_DOMAIN
                | SO_PROTOCOL
                | SO_RCVTIMEO
                | SO_SNDTIMEO
        ) | (
            IPPROTO_TCP,
            TCP_NODELAY
                | TCP_MAXSEG
                | TCP_CORK
                | TCP_SYNCNT
                | TCP_LINGER2
                | TCP_DEFER_ACCEPT
                | TCP_WINDOW_CLAMP
        )
    )
}

/// Fast Tier-1 `getsockopt(2)` for Inet sockets (`SOL_SOCKET` / `IPPROTO_TCP`
/// pure-read options). Resolves the `SocketFile` and validates its capability in
/// a single `with_files_and_cap_ptrs_locked` pass, and copies out `(optval, optlen)`
/// in a single `copy_to_user_segs_on_cpu` scope.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_getsockopt_fast_on_cpu(
    cpu: usize,
    pid: ProcessId,
    files_ptr: usize,
    cap_ptr: usize,
    net_ns_id: cap::NamespaceId,
    fd: i32,
    level: i32,
    optname: i32,
    optval: *mut u8,
    optlen: *mut u32,
) -> Option<SyscallResult> {
    if files_ptr == 0 || cap_ptr == 0 || fd < 0 || optlen.is_null() {
        return None;
    }
    if !is_fast_getsockopt_option(level, optname) {
        return None;
    }

    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let Some(fd_obj) = files.get_fd_direct(fd) else {
                return Some(Err(SyscallError::EBADF));
            };
            let any = fd_obj.as_any();
            let Some(sock_file) = any.downcast_ref::<SocketFile>() else {
                return None;
            };
            let cap_id = sock_file.cap_id_val();
            let socket_id = sock_file.socket_id;
            let cap_ok = cap_table
                .with_entry(cap_id, |entry| match &entry.object {
                    cap::CapObject::Socket(ref h) if h.socket_id == socket_id => Ok(()),
                    _ => Err(SyscallError::ENOTSOCK),
                })
                .map_err(cap_error_to_syscall);
            match cap_ok {
                Ok(Ok(())) => Some(Ok(socket_id)),
                Ok(Err(e)) | Err(e) => Some(Err(e)),
            }
        })
    }?;
    let socket_id = match resolved {
        Ok(id) => id,
        Err(e) => return Some(Err(e)),
    };
    let Some(socket) = net::socket_table().get(socket_id) else {
        return Some(Err(SyscallError::EBADF));
    };
    if socket.net_ns_id != net_ns_id {
        return Some(Err(SyscallError::EACCES));
    }

    let mut len_bytes = [0u8; 4];
    if crate::usercopy::copy_from_user_safe_on_cpu(cpu, pid, &mut len_bytes, optlen as *const u8)
        .is_err()
    {
        return Some(Err(SyscallError::EFAULT));
    }
    let provided_len = u32::from_ne_bytes(len_bytes);
    if (provided_len as i32) < 0 {
        return Some(Err(SyscallError::EINVAL));
    }

    let write_bytes = |data: &[u8]| -> SyscallResult {
        let cur_cpu = cpu_local::current_cpu_id();
        let write_len = core::cmp::min(provided_len as usize, data.len());
        let out_len = (write_len as u32).to_ne_bytes();
        if write_len > 0 {
            if optval.is_null() {
                return Err(SyscallError::EFAULT);
            }
            let segs: [(*mut u8, &[u8]); 2] =
                [(optval, &data[..write_len]), (optlen as *mut u8, &out_len)];
            crate::usercopy::copy_to_user_segs_on_cpu(cur_cpu, pid, &segs)
                .map_err(|_| SyscallError::EFAULT)?;
        } else {
            crate::usercopy::copy_to_user_safe_on_cpu(cur_cpu, pid, optlen as *mut u8, &out_len)
                .map_err(|_| SyscallError::EFAULT)?;
        }
        Ok(0)
    };
    dispatch_fast_inet_getsockopt(&socket, level, optname, provided_len, write_bytes)
}

#[inline]
fn dispatch_fast_inet_getsockopt(
    socket: &net::SocketState,
    level: i32,
    optname: i32,
    provided_len: u32,
    write_bytes: impl Fn(&[u8]) -> SyscallResult,
) -> Option<SyscallResult> {
    let write_i32 = |v: i32| -> SyscallResult { write_bytes(&v.to_ne_bytes()) };

    let res = match (level, optname) {
        (SOL_SOCKET, SO_DONTROUTE) => write_i32(i32::from(socket.dontroute())),
        (SOL_SOCKET, SO_BROADCAST) => write_i32(i32::from(socket.broadcast())),
        (SOL_SOCKET, SO_NO_CHECK) => write_i32(i32::from(socket.no_check())),
        (SOL_SOCKET, SO_PRIORITY) => write_i32(socket.priority()),
        (SOL_SOCKET, SO_REUSEADDR) => write_i32(i32::from(socket.reuseaddr())),
        (SOL_SOCKET, SO_REUSEPORT) => write_i32(i32::from(socket.reuseport())),
        (SOL_SOCKET, SO_RCVLOWAT) => write_i32(socket.rcvlowat()),
        (SOL_SOCKET, SO_SNDLOWAT) => get_sndlowat_option(provided_len as usize, write_bytes),
        (SOL_SOCKET, SO_MARK) => write_i32(socket.mark() as i32),
        (SOL_SOCKET, SO_BUSY_POLL) => write_i32(socket.busy_poll() as i32),
        (SOL_SOCKET, SO_LINGER) => {
            get_linger_option(socket.linger(), provided_len as usize, write_bytes)
        }
        (SOL_SOCKET, SO_KEEPALIVE) => write_i32(i32::from(socket.keepalive())),
        (SOL_SOCKET, SO_ZEROCOPY) => write_i32(i32::from(socket.zerocopy())),
        (SOL_SOCKET, SO_TIMESTAMP) => write_i32(i32::from(socket.so_timestamp())),
        (SOL_SOCKET, SO_TIMESTAMPNS) => write_i32(i32::from(socket.so_timestampns())),
        (SOL_SOCKET, SO_RCVBUF) => write_i32(socket.rcvbuf() as i32),
        (SOL_SOCKET, SO_SNDBUF) => write_i32(socket.sndbuf() as i32),
        (SOL_SOCKET, SO_TYPE) => write_i32(match socket.ty {
            net::SocketType::Stream => 1,
            net::SocketType::Dgram => 2,
        }),
        (SOL_SOCKET, SO_ACCEPTCONN) => write_i32(i32::from(socket.is_listening())),
        (SOL_SOCKET, SO_DOMAIN) => write_i32(match socket.domain {
            net::SocketDomain::Inet4 => AF_INET as i32,
            net::SocketDomain::Inet6 => AF_INET6 as i32,
        }),
        (SOL_SOCKET, SO_PROTOCOL) => write_i32(match socket.proto {
            net::SocketProtocol::Tcp => IPPROTO_TCP,
            net::SocketProtocol::Udp => net::SocketProtocol::IPPROTO_UDP as i32,
        }),
        (SOL_SOCKET, SO_RCVTIMEO | SO_SNDTIMEO) => {
            let us = if optname == SO_RCVTIMEO {
                socket.rcvtimeo_us()
            } else {
                socket.sndtimeo_us()
            };
            let tv_sec = (us / 1_000_000) as i64;
            let tv_usec = (us % 1_000_000) as i64;
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&tv_sec.to_ne_bytes());
            buf[8..16].copy_from_slice(&tv_usec.to_ne_bytes());
            write_bytes(&buf)
        }
        (IPPROTO_TCP, _) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                Err(SyscallError::ENOPROTOOPT)
            } else {
                match optname {
                    TCP_NODELAY => write_i32(i32::from(socket.nodelay())),
                    TCP_MAXSEG => write_i32(socket.tcp_maxseg() as i32),
                    TCP_CORK => write_i32(i32::from(socket.tcp_cork())),
                    TCP_KEEPIDLE => write_i32(socket.tcp_keepidle() as i32),
                    TCP_KEEPINTVL => write_i32(socket.tcp_keepintvl() as i32),
                    TCP_KEEPCNT => write_i32(socket.tcp_keepcnt() as i32),
                    TCP_SYNCNT => write_i32(socket.tcp_syncnt() as i32),
                    TCP_LINGER2 => write_i32(socket.tcp_linger2()),
                    TCP_DEFER_ACCEPT => write_i32(socket.tcp_defer_accept() as i32),
                    TCP_WINDOW_CLAMP => write_i32(socket.tcp_window_clamp() as i32),
                    _ => return None,
                }
            }
        }
        _ => return None,
    };
    Some(res)
}

/// Validate the signed `optlen` value read from userspace on `getsockopt(2)`.
#[inline]
pub(super) fn validate_getsockopt_optlen(provided_len: u32) -> Result<u32, SyscallError> {
    if (provided_len as i32) < 0 {
        return Err(SyscallError::EINVAL);
    }
    Ok(provided_len)
}

/// Dispatch an Inet `getsockopt(2)` option after descriptor resolution and
/// `optlen` validation, writing any response payload through `write_bytes`.
pub(super) fn dispatch_inet_getsockopt<F>(
    socket: &net::SocketState,
    level: i32,
    optname: i32,
    provided_len: u32,
    mut write_bytes: F,
) -> SyscallResult
where
    F: FnMut(&[u8]) -> SyscallResult,
{
    macro_rules! write_i32 {
        ($val:expr) => {{
            let v: i32 = $val;
            write_bytes(&v.to_ne_bytes())
        }};
    }

    match (level, optname) {
        (SOL_SOCKET, SO_DONTROUTE) => write_i32!(i32::from(socket.dontroute())),
        (SOL_SOCKET, SO_BROADCAST) => write_i32!(i32::from(socket.broadcast())),
        (SOL_SOCKET, SO_NO_CHECK) => write_i32!(i32::from(socket.no_check())),
        (SOL_SOCKET, SO_PRIORITY) => write_i32!(socket.priority()),
        (SOL_SOCKET, SO_REUSEADDR) => write_i32!(i32::from(socket.reuseaddr())),
        (SOL_SOCKET, SO_REUSEPORT) => write_i32!(i32::from(socket.reuseport())),
        (SOL_SOCKET, SO_RCVLOWAT) => write_i32!(socket.rcvlowat()),
        (SOL_SOCKET, SO_SNDLOWAT) => get_sndlowat_option(provided_len as usize, write_bytes),
        (SOL_SOCKET, SO_MARK) => write_i32!(socket.mark() as i32),
        (SOL_SOCKET, SO_BUSY_POLL) => write_i32!(socket.busy_poll() as i32),
        (SOL_SOCKET, SO_LINGER) => {
            get_linger_option(socket.linger(), provided_len as usize, write_bytes)
        }
        (SOL_SOCKET, SO_KEEPALIVE) => write_i32!(i32::from(socket.keepalive())),
        (SOL_SOCKET, SO_ZEROCOPY) => write_i32!(i32::from(socket.zerocopy())),
        (SOL_SOCKET, SO_TIMESTAMP) => write_i32!(i32::from(socket.so_timestamp())),
        (SOL_SOCKET, SO_TIMESTAMPNS) => write_i32!(i32::from(socket.so_timestampns())),
        (SOL_SOCKET, SO_RCVBUF) => write_i32!(socket.rcvbuf() as i32),
        (SOL_SOCKET, SO_SNDBUF) => write_i32!(socket.sndbuf() as i32),
        (SOL_SOCKET, SO_TYPE) => {
            let raw_ty = match socket.ty {
                net::SocketType::Stream => 1,
                net::SocketType::Dgram => 2,
            };
            write_i32!(raw_ty)
        }
        (SOL_SOCKET, SO_ERROR) => write_i32!(socket.take_pending_error()),
        (SOL_SOCKET, SO_ACCEPTCONN) => write_i32!(i32::from(socket.is_listening())),
        (SOL_SOCKET, SO_DOMAIN) => {
            let raw_dom = match socket.domain {
                net::SocketDomain::Inet4 => AF_INET as i32,
                net::SocketDomain::Inet6 => AF_INET6 as i32,
            };
            write_i32!(raw_dom)
        }
        (SOL_SOCKET, SO_PROTOCOL) => {
            let raw_proto = match socket.proto {
                net::SocketProtocol::Tcp => IPPROTO_TCP,
                net::SocketProtocol::Udp => net::SocketProtocol::IPPROTO_UDP as i32,
            };
            write_i32!(raw_proto)
        }
        (SOL_SOCKET, SO_BINDTODEVICE) => {
            let (name_buf, len) = socket.bind_device();
            if len == 0 {
                return write_bytes(&[]);
            }
            let needed = len + 1;
            if (provided_len as usize) < needed {
                return Err(SyscallError::EINVAL);
            }
            let mut out = [0u8; 17];
            out[..len].copy_from_slice(&name_buf[..len]);
            out[len] = 0;
            write_bytes(&out[..needed])
        }
        (SOL_SOCKET, SO_RCVTIMEO | SO_SNDTIMEO) => {
            let us = if optname == SO_RCVTIMEO {
                socket.rcvtimeo_us()
            } else {
                socket.sndtimeo_us()
            };
            let tv_sec = (us / 1_000_000) as i64;
            let tv_usec = (us % 1_000_000) as i64;
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&tv_sec.to_ne_bytes());
            buf[8..16].copy_from_slice(&tv_usec.to_ne_bytes());
            write_bytes(&buf)
        }
        (IPPROTO_TCP, TCP_NODELAY) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.nodelay()))
        }
        (IPPROTO_TCP, TCP_MAXSEG) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_maxseg() as i32)
        }
        (IPPROTO_TCP, TCP_CORK) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.tcp_cork()))
        }
        (IPPROTO_TCP, TCP_KEEPIDLE) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_keepidle() as i32)
        }
        (IPPROTO_TCP, TCP_KEEPINTVL) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_keepintvl() as i32)
        }
        (IPPROTO_TCP, TCP_KEEPCNT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_keepcnt() as i32)
        }
        (IPPROTO_TCP, TCP_SYNCNT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_syncnt() as i32)
        }
        (IPPROTO_TCP, TCP_LINGER2) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_linger2())
        }
        (IPPROTO_TCP, TCP_DEFER_ACCEPT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_defer_accept() as i32)
        }
        (IPPROTO_TCP, TCP_WINDOW_CLAMP) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_window_clamp() as i32)
        }
        (IPPROTO_TCP, TCP_INFO) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let info_bytes = socket.tcp_info_snapshot().to_linux_bytes();
            write_bytes(&info_bytes)
        }
        (IPPROTO_TCP, TCP_QUICKACK) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.tcp_quickack()))
        }
        (IPPROTO_TCP, TCP_USER_TIMEOUT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_user_timeout() as i32)
        }
        (IPPROTO_TCP, TCP_CONGESTION) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            let name = socket.tcp_congestion().as_name().as_bytes();
            let mut buf = [0u8; net::TCP_CA_NAME_MAX];
            let n = core::cmp::min(name.len(), buf.len() - 1);
            buf[..n].copy_from_slice(&name[..n]);
            buf[n] = 0;
            write_bytes(&buf[..=n])
        }
        (IPPROTO_TCP, TCP_FASTOPEN) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.tcp_fastopen_qlen() as i32)
        }
        (IPPROTO_TCP, TCP_FASTOPEN_CONNECT) => {
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.tcp_fastopen_connect()))
        }
        (IPPROTO_IP, IP_TOS) => write_i32!(socket.ip_tos() as i32),
        (IPPROTO_IP, IP_TTL) => write_i32!(socket.ip_ttl() as i32),
        (IPPROTO_IP, IP_PKTINFO) => write_i32!(i32::from(socket.ip_pktinfo())),
        (IPPROTO_IP, IP_RECVTTL) => write_i32!(i32::from(socket.ip_recvttl())),
        (IPPROTO_IP, IP_RECVTOS) => write_i32!(i32::from(socket.ip_recvtos())),
        (IPPROTO_IP, IP_RECVERR) => write_i32!(i32::from(socket.ip_recverr())),
        (IPPROTO_IP, IP_FREEBIND) => write_i32!(i32::from(socket.ip_freebind())),
        (IPPROTO_IP, IP_TRANSPARENT) => write_i32!(i32::from(socket.ip_transparent())),
        (IPPROTO_IP, IP_MULTICAST_IF) => write_bytes(&socket.multicast_if().0),
        (IPPROTO_IP, IP_MULTICAST_TTL) => write_i32!(socket.multicast_ttl() as i32),
        (IPPROTO_IP, IP_MULTICAST_LOOP) => write_i32!(i32::from(socket.multicast_loop())),
        (IPPROTO_IP, SO_ORIGINAL_DST) => {
            if socket.domain != net::SocketDomain::Inet4 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            if (provided_len as usize) < core::mem::size_of::<SockAddrIn>() {
                return Err(SyscallError::EINVAL);
            }
            let (local_ip, local_port) = match (socket.local_ip(), socket.local_port()) {
                (Some(ip), Some(port)) if port != 0 => (ip, port),
                _ => return Err(SyscallError::ENOENT),
            };
            let (remote_ip, remote_port) = match (socket.remote_ip(), socket.remote_port()) {
                (Some(ip), Some(port)) if port != 0 => (ip, port),
                _ => return Err(SyscallError::ENOENT),
            };
            let proto = match socket.proto {
                net::SocketProtocol::Tcp => net::Ipv4Proto::Tcp as u8,
                net::SocketProtocol::Udp => net::Ipv4Proto::Udp as u8,
                _ => return Err(SyscallError::ENOENT),
            };
            let (orig_ip, orig_port) = net::nat::lookup_original_dst(
                socket.net_ns_id.0,
                proto,
                net::Ipv4Addr(remote_ip),
                remote_port,
                net::Ipv4Addr(local_ip),
                local_port,
            )
            .ok_or(SyscallError::ENOENT)?;
            let mut raw = [0u8; core::mem::size_of::<SockAddrIn>()];
            raw[0..2].copy_from_slice(&(AF_INET as u16).to_ne_bytes());
            raw[2..4].copy_from_slice(&orig_port.to_be_bytes());
            raw[4..8].copy_from_slice(&orig_ip.0);
            write_bytes(&raw)
        }
        // Linux without ip_tables has no table or revision handlers.
        (
            IPPROTO_IP,
            IPT_SO_GET_INFO
            | IPT_SO_GET_ENTRIES
            | IPT_SO_GET_REVISION_MATCH
            | IPT_SO_GET_REVISION_TARGET,
        ) => Err(SyscallError::ENOPROTOOPT),
        (IPPROTO_IPV6, IPV6_V6ONLY) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.ipv6_v6only()))
        }
        (IPPROTO_IPV6, IPV6_UNICAST_HOPS) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.ipv6_unicast_hops() as i32)
        }
        (IPPROTO_IPV6, IPV6_TCLASS) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.ipv6_tclass() as i32)
        }
        (IPPROTO_IPV6, IPV6_RECVPKTINFO) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.ipv6_recvpktinfo()))
        }
        (IPPROTO_IPV6, IPV6_RECVHOPLIMIT) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.ipv6_recvhoplimit()))
        }
        (IPPROTO_IPV6, IPV6_RECVTCLASS) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.ipv6_recvtclass()))
        }
        (IPPROTO_IPV6, IPV6_RECVERR) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.ipv6_recverr()))
        }
        (IPPROTO_IPV6, IPV6_MULTICAST_IF) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.ipv6_multicast_if() as i32)
        }
        (IPPROTO_IPV6, IPV6_MULTICAST_HOPS) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(socket.ipv6_multicast_hops() as i32)
        }
        (IPPROTO_IPV6, IPV6_MULTICAST_LOOP) => {
            if socket.domain != net::SocketDomain::Inet6 {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.ipv6_multicast_loop()))
        }
        (SOL_UDP, UDP_SEGMENT) => {
            // SOL_UDP (17) / UDP_SEGMENT (103)
            if socket.proto != net::SocketProtocol::Udp {
                return Err(SyscallError::ENOPROTOOPT);
            }
            write_i32!(i32::from(socket.udp_gso_size()))
        }
        _ => Err(SyscallError::ENOPROTOOPT),
    }
}

#[cfg(test)]
pub(crate) fn probe_legacy_iptables_getsockopt_in_ns(ns_id: u64) -> Result<(), SyscallError> {
    struct CloseSock(u64);
    impl Drop for CloseSock {
        fn drop(&mut self) {
            net::socket_table().close(self.0);
        }
    }

    let label = net::SocketLabel {
        creator: lsm::ProcessCtx::new(0, 0, 0, 0, 0, 0),
        secmark: 0,
    };
    let sock = net::socket_table()
        .create_udp_socket(label, cap::NamespaceId(ns_id))
        .map_err(|_| SyscallError::ENOMEM)?;
    let _close = CloseSock(sock.id);
    for opt in [
        IPT_SO_GET_INFO,
        IPT_SO_GET_ENTRIES,
        IPT_SO_GET_REVISION_MATCH,
        IPT_SO_GET_REVISION_TARGET,
    ] {
        let res = dispatch_inet_getsockopt(&sock, IPPROTO_IP, opt, 96, |_| {
            panic!("legacy iptables getsockopt {opt} must not write output buffer");
        });
        assert_eq!(
            res,
            Err(SyscallError::ENOPROTOOPT),
            "legacy iptables getsockopt {opt} in ns {ns_id} must fail closed"
        );
    }
    Ok(())
}

/// sys_getsockopt - Get options on a socket (syscall 55).
pub(super) fn sys_getsockopt(
    fd: i32,
    level: i32,
    optname: i32,
    optval: *mut u8,
    optlen: *mut u32,
    entry_proc: Option<&ProcessArc>,
) -> SyscallResult {
    if let Some((cap_id, netlink_id, _)) = try_netlink_handle_from_fd(fd)? {
        let (_entry, sock) = resolve_netlink_socket(cap_id, netlink_id)?;
        return sys_netlink_getsockopt(sock, level, optname, optval, optlen);
    }
    if let Some((cap_id, packet_id, _)) = try_packet_handle_from_fd(fd)? {
        let (_entry, sock) = resolve_packet_socket(cap_id, packet_id)?;
        return sys_packet_getsockopt(sock, level, optname, optval, optlen);
    }
    if let Some(vsock) = super::vsock_sock::try_vsock_from_fd(fd)? {
        return super::vsock_sock::sys_vsock_getsockopt(&vsock, level, optname, optval, optlen);
    }
    let socket = match resolve_socket_meta_fd(fd, entry_proc, false)? {
        ResolvedSocketMeta::Unix { socket, .. } => {
            return sys_unix_getsockopt_resolved(socket, level, optname, optval, optlen);
        }
        ResolvedSocketMeta::Inet { socket, .. } => socket,
    };

    if optlen.is_null() {
        return Err(SyscallError::EFAULT);
    }

    validate_user_ptr_mut(optlen as *mut u8, 4)?;
    let mut len_bytes = [0u8; 4];
    copy_from_user(&mut len_bytes, optlen as *const u8)?;
    let provided_len = validate_getsockopt_optlen(u32::from_ne_bytes(len_bytes))?;

    dispatch_inet_getsockopt(&socket, level, optname, provided_len, |data| {
        let write_len = core::cmp::min(provided_len as usize, data.len());
        if write_len > 0 {
            if optval.is_null() {
                return Err(SyscallError::EFAULT);
            }
            validate_user_ptr_mut(optval, write_len)?;
            copy_to_user(optval, &data[..write_len])?;
        }
        let out_len = (write_len as u32).to_ne_bytes();
        copy_to_user(optlen as *mut u8, &out_len)?;
        Ok(0)
    })
}

/// sys_shutdown - Shutdown TCP connection (syscall 48).
///
/// Implements graceful connection shutdown per RFC 793.
///
/// # Arguments
/// * `fd` - Socket file descriptor
/// * `how` - Shutdown mode: 0 = SHUT_RD, 1 = SHUT_WR, 2 = SHUT_RDWR
///
/// # State Transitions
/// - ESTABLISHED + SHUT_WR → FIN_WAIT_1 (sends FIN)
/// - CLOSE_WAIT + SHUT_WR → LAST_ACK (sends FIN)
///
/// # Security
/// - Verifies CapRights::WRITE for SHUT_WR/SHUT_RDWR
/// - Invokes LSM hook_net_shutdown for policy check
enum ResolvedShutdownTarget {
    Unix {
        cap_id: cap::CapId,
        unix_id: u64,
        cached_sock: Option<Arc<crate::unix_socket::UnixSocketState>>,
        rights: cap::CapRights,
    },
    Inet {
        cap_id: cap::CapId,
        socket_id: u64,
        rights: cap::CapRights,
    },
}

#[inline]
fn resolve_shutdown_fd_checked<F>(
    desc: &crate::process::FileDescriptor,
    how: i32,
    mut check_cap: F,
) -> Result<ResolvedShutdownTarget, SyscallError>
where
    F: FnMut(
        cap::CapId,
        &dyn Fn(&cap::CapEntry) -> Result<cap::CapRights, SyscallError>,
    ) -> Result<cap::CapRights, SyscallError>,
{
    let any = desc.as_any();
    if let Some(usf) = any.downcast_ref::<UnixSocketFile>() {
        if !(0..=2).contains(&how) {
            return Err(SyscallError::EINVAL);
        }
        let cap_id = usf.cap_id_val();
        let unix_id = usf.unix_id;
        let rights = check_cap(cap_id, &|entry| match &entry.object {
            cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => Ok(entry.rights),
            _ => Err(SyscallError::ENOTSOCK),
        })?;
        return Ok(ResolvedShutdownTarget::Unix {
            cap_id,
            unix_id,
            cached_sock: usf.cached_sock_upgrade(),
            rights,
        });
    }
    if any.is::<NetlinkSocketFile>() || any.is::<PacketSocketFile>() {
        return Err(SyscallError::EOPNOTSUPP);
    }
    if !(0..=2).contains(&how) {
        return Err(SyscallError::EINVAL);
    }
    if let Some(sf) = any.downcast_ref::<SocketFile>() {
        let cap_id = sf.cap_id_val();
        let socket_id = sf.socket_id;
        let rights = check_cap(cap_id, &|entry| match &entry.object {
            cap::CapObject::Socket(ref h) if h.socket_id == socket_id => Ok(entry.rights),
            _ => Err(SyscallError::ENOTSOCK),
        })?;
        return Ok(ResolvedShutdownTarget::Inet {
            cap_id,
            socket_id,
            rights,
        });
    }
    Err(SyscallError::ENOTSOCK)
}

#[inline]
fn execute_shutdown_target(
    target: ResolvedShutdownTarget,
    caller_ns_id: cap::NamespaceId,
    how: i32,
    ctx: &lsm::ProcessCtx,
) -> SyscallResult {
    const SHUT_RD: i32 = 0;

    match target {
        ResolvedShutdownTarget::Unix {
            cap_id,
            unix_id,
            cached_sock,
            rights,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => crate::unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?,
            };
            if sock.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            if how != SHUT_RD && !rights.allows(cap::CapRights::WRITE) {
                return Err(SyscallError::EACCES);
            }
            if !lsm::is_permissive_noop() {
                let lsm_ctx = sock.lsm_ctx(Some(cap_id));
                lsm::hook_net_shutdown(ctx, &lsm_ctx, how).map_err(lsm_error_to_syscall)?;
            }
            crate::unix_socket::shutdown_unix(&sock, how)?;
            Ok(0)
        }
        ResolvedShutdownTarget::Inet {
            cap_id,
            socket_id,
            rights,
        } => {
            let socket = net::socket_table()
                .get(socket_id)
                .ok_or(SyscallError::EBADF)?;
            if socket.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            if socket.ty != net::SocketType::Stream || socket.proto != net::SocketProtocol::Tcp {
                return Err(SyscallError::EOPNOTSUPP);
            }
            if how != SHUT_RD && !rights.allows(cap::CapRights::WRITE) {
                return Err(SyscallError::EACCES);
            }
            if is_native_v6_peer(&socket) {
                let mut net_ctx = net::socket_table().ctx_from_socket(&socket);
                net_ctx.cap = Some(cap_id);
                lsm::hook_net_shutdown(ctx, &net_ctx, how).map_err(lsm_error_to_syscall)?;
                if how != SHUT_RD {
                    net::socket_table()
                        .tcp_v6_shutdown_wr(&socket)
                        .map_err(socket_error_to_syscall)?;
                }
                return Ok(0);
            }
            match net::socket_table().tcp_shutdown(&socket, ctx, cap_id, how) {
                Ok(Some(fin_segment)) => {
                    if let Some(dst_ip) = socket.remote_ip() {
                        let src_ip = socket
                            .local_ip()
                            .map(net::Ipv4Addr)
                            .filter(|ip| !ip.is_unspecified());
                        let _ = net::transmit_tcp_segment_opts(
                            src_ip,
                            net::Ipv4Addr(dst_ip),
                            &fin_segment,
                            socket.net_ns_id.0,
                            socket.ip_ttl(),
                        );
                    }
                    Ok(0)
                }
                Ok(None) => Ok(0),
                Err(e) => Err(socket_error_to_syscall(e)),
            }
        }
    }
}

/// Tier-1 fast-leaf `shutdown(48)` using pre-verified `(files_ptr, cap_ptr, net_ns_id)`
/// and `FastLeafSlot` credentials (single lock instead of 6).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn sys_shutdown_fast_on_cpu(
    pid: ProcessId,
    tgid: ProcessId,
    uid_gid: u64,
    euid_egid: u64,
    files_ptr: usize,
    cap_ptr: usize,
    caller_ns_id: cap::NamespaceId,
    fd: i32,
    how: i32,
) -> Option<SyscallResult> {
    if files_ptr == 0 || cap_ptr == 0 {
        return None;
    }
    if fd < 0 {
        return Some(Err(SyscallError::EBADF));
    }
    let resolved = unsafe {
        crate::process::with_files_and_cap_ptrs_locked(files_ptr, cap_ptr, |files, cap_table| {
            let desc = match files.get_fd_direct(fd) {
                Some(d) => d,
                None => return Some(Err(SyscallError::EBADF)),
            };
            if desc.as_any().is::<super::vsock_sock::VsockSocketFile>() {
                return None;
            }
            Some(resolve_shutdown_fd_checked(&desc, how, |cap_id, check| {
                cap_table
                    .with_entry(cap_id, check)
                    .map_err(cap_error_to_syscall)?
            }))
        })
    }?;
    let target = match resolved {
        Ok(t) => t,
        Err(e) => return Some(Err(e)),
    };
    let ctx = lsm::ProcessCtx::new(
        pid,
        tgid,
        uid_gid as u32,
        (uid_gid >> 32) as u32,
        euid_egid as u32,
        (euid_egid >> 32) as u32,
    );
    Some(execute_shutdown_target(target, caller_ns_id, how, &ctx))
}

pub(super) fn sys_shutdown(fd: i32, how: i32) -> SyscallResult {
    if fd < 0 {
        return Err(SyscallError::EBADF);
    }
    if let Some(vsock) = super::vsock_sock::try_vsock_from_fd(fd)? {
        return super::vsock_sock::sys_vsock_shutdown(&vsock, how);
    }
    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let (target, caller_ns_id, ctx) = crate::process::with_process_ref(pid, |process_arc| {
        let proc = process_arc.lock();
        let desc = proc.get_fd(fd).ok_or(SyscallError::EBADF)?;
        let target = resolve_shutdown_fd_checked(&desc, how, |cap_id, check| {
            let entry = proc
                .capability_lookup(cap_id)
                .map_err(cap_error_to_syscall)?;
            check(&entry)
        })?;
        let ctx = lsm_process_ctx_from(&proc)?;
        let caller_ns_id = proc.net_ns.id();
        Ok::<_, SyscallError>((target, caller_ns_id, ctx))
    })
    .ok_or(SyscallError::ESRCH)??;
    execute_shutdown_target(target, caller_ns_id, how, &ctx)
}

/// Gather a vectored `writev(2)` on a connected UDP socket (`AF_INET` / `AF_INET6`)
/// into a single atomic datagram so multi-iovec writes never split one UDP packet
/// into multiple datagrams or bypass `UDP_MAX_PAYLOAD`.
pub(super) fn send_connected_udp_writev(
    cap_id: cap::CapId,
    entry: &cap::CapEntry,
    socket: &net::SocketArc,
    ctx: &lsm::ProcessCtx,
    iovs: &[super::fs::Iovec],
) -> SyscallResult {
    if !entry.rights.allows(cap::CapRights::WRITE) {
        return Err(SyscallError::EACCES);
    }
    let total_req = iovec_total_len(iovs)?;
    if total_req > UDP_MAX_PAYLOAD {
        return Err(SyscallError::EMSGSIZE);
    }
    for iov in iovs.iter().filter(|v| v.iov_len != 0) {
        validate_user_ptr(iov.iov_base, iov.iov_len)?;
    }
    let mut data = try_admitted_zeroed_buffer(mm::HeapClass::SocketPayload, total_req)?;
    let mut off = 0usize;
    for iov in iovs.iter().filter(|v| v.iov_len != 0) {
        copy_from_user(&mut data[off..off + iov.iov_len], iov.iov_base)?;
        off += iov.iov_len;
    }
    match socket.domain {
        net::SocketDomain::Inet6 => {
            let Some((rip6, rport, rscope, rscope_stale)) = socket.remote_v6_for_send() else {
                return Err(SyscallError::EDESTADDRREQ);
            };
            if rscope_stale {
                return Err(SyscallError::ENODEV);
            }
            let dst_ip6 = net::Ipv6Addr(rip6);
            if let Some(v4) = dst_ip6.to_ipv4_mapped() {
                if socket.ipv6_v6only() {
                    return Err(SyscallError::ENETUNREACH);
                }
                return send_udp_payload(socket, ctx, cap_id, v4, rport, &data);
            }
            net::socket_table()
                .send_udp_v6_loopback_opts(
                    socket,
                    ctx,
                    cap_id,
                    dst_ip6,
                    rport,
                    net::UdpV6SendOpts {
                        scope_id: Some(rscope),
                        connected_scope: true,
                        ..net::UdpV6SendOpts::default()
                    },
                    &data,
                )
                .map_err(socket_error_to_syscall)
        }
        net::SocketDomain::Inet4 => {
            let (Some(rip), Some(rport)) = (socket.remote_ip(), socket.remote_port()) else {
                return Err(SyscallError::EDESTADDRREQ);
            };
            let dst_ip = normalize_v4_dst_ip(net::Ipv4Addr(rip));
            send_udp_payload(socket, ctx, cap_id, dst_ip, rport, &data)
        }
        _ => Err(SyscallError::EDESTADDRREQ),
    }
}

/// Raw capability/context snapshot captured under the process/FD-table lock for
/// a pinned socket descriptor, finalized into [`ResolvedSocketFd`] outside the lock.
pub(super) enum RawPinnedSocket {
    Inet {
        cap_id: cap::CapId,
        socket_id: u64,
        entry: cap::CapEntry,
        caller_ns_id: cap::NamespaceId,
        ctx: lsm::ProcessCtx,
    },
    Unix {
        cap_id: cap::CapId,
        unix_id: u64,
        cached_sock: Option<Arc<crate::unix_socket::UnixSocketState>>,
        entry: cap::CapEntry,
        caller_ns_id: cap::NamespaceId,
        ctx: lsm::ProcessCtx,
        cred: crate::unix_socket::UnixPeerCred,
        eff_ids: crate::process::EffectiveHostIdSnapshot,
        non_root_user_ns: Option<Arc<crate::user_namespace::UserNamespace>>,
    },
    Netlink {
        cap_id: cap::CapId,
        netlink_id: u64,
        cached_sock: Option<Arc<crate::netlink::NetlinkSocketState>>,
        entry: cap::CapEntry,
        ctx: lsm::ProcessCtx,
    },
    Packet {
        cap_id: cap::CapId,
        packet_id: u64,
        cached_sock: Option<Arc<crate::packet_sock::PacketSocketState>>,
        entry: cap::CapEntry,
        caller_ns_id: cap::NamespaceId,
        ctx: lsm::ProcessCtx,
    },
}

/// Capture the socket capability entry and LSM/credential snapshot while holding
/// `proc`'s lock alongside the FD lookup, closing any race with concurrent final
/// `close(fd)` capability revocation.
pub(super) fn capture_pinned_socket_from_locked_proc(
    proc: &crate::process::Process,
    desc: &crate::process::FileDescriptor,
    need_unix_cred: bool,
) -> Result<Option<RawPinnedSocket>, SyscallError> {
    let any = desc.as_any();
    if let Some(sock_file) = any.downcast_ref::<SocketFile>() {
        let cap_id = sock_file.cap_id_val();
        let socket_id = sock_file.socket_id;
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        match &entry.object {
            cap::CapObject::Socket(ref h) if h.socket_id == socket_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }
        let caller_ns_id = proc.net_ns.id();
        let ctx = lsm_process_ctx_from(proc)?;
        Ok(Some(RawPinnedSocket::Inet {
            cap_id,
            socket_id,
            entry,
            caller_ns_id,
            ctx,
        }))
    } else if let Some(nl_file) = any.downcast_ref::<NetlinkSocketFile>() {
        let cap_id = nl_file.cap_id_val();
        let netlink_id = nl_file.netlink_id;
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        match &entry.object {
            cap::CapObject::NetlinkSocket(ref h) if h.socket_id == netlink_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }
        let ctx = lsm_process_ctx_from(proc)?;
        let cached_sock = nl_file.cached_sock_upgrade();
        Ok(Some(RawPinnedSocket::Netlink {
            cap_id,
            netlink_id,
            cached_sock,
            entry,
            ctx,
        }))
    } else if let Some(pkt_file) = any.downcast_ref::<PacketSocketFile>() {
        let cap_id = pkt_file.cap_id_val();
        let packet_id = pkt_file.packet_id;
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        match &entry.object {
            cap::CapObject::PacketSocket(ref h) if h.socket_id == packet_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }
        let caller_ns_id = proc.net_ns.id();
        let ctx = lsm_process_ctx_from(proc)?;
        let cached_sock = pkt_file.cached_sock_upgrade();
        Ok(Some(RawPinnedSocket::Packet {
            cap_id,
            packet_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
        }))
    } else if let Some(unix_file) = any.downcast_ref::<UnixSocketFile>() {
        let cap_id = unix_file.cap_id_val();
        let unix_id = unix_file.unix_id;
        let entry = proc
            .capability_lookup(cap_id)
            .map_err(cap_error_to_syscall)?;
        match &entry.object {
            cap::CapObject::UnixSocket(ref h) if h.socket_id == unix_id => {}
            _ => return Err(SyscallError::ENOTSOCK),
        }
        let caller_ns_id = proc.net_ns.id();
        let creds = proc.try_credentials_read().ok_or(SyscallError::EAGAIN)?;
        let ctx = lsm_process_ctx_from_credentials(proc, &creds);
        let eff_ids = creds.effective_host_id_snapshot();
        drop(creds);
        let cached_sock = unix_file.cached_sock_upgrade();
        let (cred, non_root_user_ns) = if !need_unix_cred {
            (crate::unix_socket::UnixPeerCred::default(), None)
        } else if proc.user_ns.is_root() {
            (
                crate::unix_socket::UnixPeerCred {
                    host_tgid: proc.tgid,
                    host_uid: Some(eff_ids.euid),
                    host_gid: Some(eff_ids.egid),
                },
                None,
            )
        } else {
            (
                crate::unix_socket::UnixPeerCred {
                    host_tgid: proc.tgid,
                    host_uid: None,
                    host_gid: None,
                },
                Some(proc.user_ns.clone()),
            )
        };
        Ok(Some(RawPinnedSocket::Unix {
            cap_id,
            unix_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
            cred,
            eff_ids,
            non_root_user_ns,
        }))
    } else {
        Ok(None)
    }
}

/// Complete socket table resolution and user-namespace credential translation
/// strictly outside the process/FD-table lock.
pub(super) fn finalize_pinned_socket(
    raw: RawPinnedSocket,
) -> Result<ResolvedSocketFd, SyscallError> {
    match raw {
        RawPinnedSocket::Inet {
            cap_id,
            socket_id,
            entry,
            caller_ns_id,
            ctx,
        } => {
            let socket = net::socket_table()
                .get(socket_id)
                .ok_or(SyscallError::EBADF)?;
            if socket.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = (socket.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
            Ok(ResolvedSocketFd::Inet {
                cap_id,
                entry,
                socket,
                nonblock,
                ctx,
            })
        }
        RawPinnedSocket::Unix {
            cap_id,
            unix_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
            mut cred,
            eff_ids,
            non_root_user_ns,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => crate::unix_socket::get_unix_socket(unix_id).ok_or(SyscallError::EBADF)?,
            };
            if sock.net_ns_id != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = (sock.file_status_flags() & crate::process::FILE_STATUS_NONBLOCK) != 0;
            if let Some(user_ns) = non_root_user_ns {
                let (host_uid, host_gid) = eff_ids.host_effective_ids(&user_ns);
                cred.host_uid = host_uid;
                cred.host_gid = host_gid;
            }
            Ok(ResolvedSocketFd::Unix {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                cred,
            })
        }
        RawPinnedSocket::Netlink {
            cap_id,
            netlink_id,
            cached_sock,
            entry,
            ctx,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => {
                    crate::netlink::get_netlink_socket(netlink_id).ok_or(SyscallError::EBADF)?
                }
            };
            let nonblock = sock.is_nonblocking();
            Ok(ResolvedSocketFd::Netlink {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            })
        }
        RawPinnedSocket::Packet {
            cap_id,
            packet_id,
            cached_sock,
            entry,
            caller_ns_id,
            ctx,
        } => {
            let sock = match cached_sock {
                Some(s) => s,
                None => {
                    crate::packet_sock::get_packet_socket(packet_id).ok_or(SyscallError::EBADF)?
                }
            };
            if sock.net_ns_id() != caller_ns_id {
                return Err(SyscallError::EACCES);
            }
            let nonblock = sock.is_nonblocking();
            Ok(ResolvedSocketFd::Packet {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            })
        }
    }
}

/// Resolve a pinned `FileDescriptor` into a `ResolvedSocketFd` if it is an
/// `AF_INET` or `AF_UNIX` socket, verifying capability rights, net_ns, LSM ctx,
/// and UNIX credentials directly against the pinned descriptor (eliminating any
/// FD-number TOCTOU under concurrent `CLONE_FILES` replacement).
pub(super) fn resolve_pinned_socket_from_desc(
    desc: &crate::process::FileDescriptor,
    need_unix_cred: bool,
) -> Result<Option<ResolvedSocketFd>, SyscallError> {
    let any = desc.as_any();
    if !any.is::<SocketFile>()
        && !any.is::<UnixSocketFile>()
        && !any.is::<NetlinkSocketFile>()
        && !any.is::<PacketSocketFile>()
    {
        return Ok(None);
    }

    let pid = current_pid().ok_or(SyscallError::ESRCH)?;
    let raw = crate::process::with_process_ref(pid, |process| {
        let proc = process.lock();
        capture_pinned_socket_from_locked_proc(&proc, desc, need_unix_cred)
    })
    .ok_or(SyscallError::ESRCH)??;
    match raw {
        Some(raw) => finalize_pinned_socket(raw).map(Some),
        None => Ok(None),
    }
}

impl ResolvedSocketFd {
    /// Send a kernel-resident byte slice over this pinned socket, delivering
    /// `SIGPIPE` on `EPIPE` uniformly for both `AF_INET` TCP and `AF_UNIX`.
    pub(super) fn send_kernel_slice(
        &self,
        data: &[u8],
        nonblock_override: bool,
    ) -> Result<usize, SyscallError> {
        if data.is_empty() {
            return Ok(0);
        }
        match self {
            ResolvedSocketFd::Inet {
                cap_id,
                entry,
                socket,
                nonblock,
                ctx,
            } => {
                if !entry.rights.allows(cap::CapRights::WRITE) {
                    return Err(SyscallError::EACCES);
                }
                let is_tcp = socket.ty == net::SocketType::Stream
                    && socket.proto == net::SocketProtocol::Tcp;
                if !is_tcp {
                    return Err(SyscallError::EOPNOTSUPP);
                }
                let flags = if nonblock_override { MSG_DONTWAIT } else { 0 };
                let send_len = data.len().min(net::tcp::TCP_MAX_SEND_SIZE);
                let res = send_tcp_payload(
                    socket,
                    ctx,
                    *cap_id,
                    &data[..send_len],
                    *nonblock || nonblock_override,
                    flags,
                );
                if matches!(res, Err(SyscallError::EPIPE)) {
                    if let Some(pid) = current_pid() {
                        let _ = crate::signal::send_signal_kernel_thread(
                            pid,
                            crate::signal::Signal::SIGPIPE,
                        );
                    }
                }
                res
            }
            ResolvedSocketFd::Unix {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                cred,
            } => {
                if !entry.rights.allows(cap::CapRights::WRITE) {
                    return Err(SyscallError::EACCES);
                }
                let lsm_ctx = sock.lsm_ctx(Some(*cap_id));
                lsm::hook_net_send(ctx, &lsm_ctx, data.len()).map_err(lsm_error_to_syscall)?;
                let flags = if nonblock_override { MSG_DONTWAIT } else { 0 };
                let timeout = unix_sock::resolve_unix_timeout(
                    sock,
                    *nonblock || nonblock_override,
                    flags,
                    true,
                );
                let send_deadline = crate::unix_socket::UnixWaitDeadline::from_timeout_ns(timeout);
                if sock.ty == crate::unix_socket::UnixSockType::Stream {
                    match crate::unix_socket::send_unix_stream_direct(
                        sock,
                        data.len(),
                        *cred,
                        timeout,
                        |off, dst| {
                            let end = off.checked_add(dst.len()).ok_or(SyscallError::EIO)?;
                            let src = data.get(off..end).ok_or(SyscallError::EIO)?;
                            dst.copy_from_slice(src);
                            Ok(())
                        },
                    ) {
                        Ok(Some(n)) => return Ok(n),
                        Ok(None) => {}
                        Err(e) => {
                            if matches!(e, SyscallError::EPIPE) {
                                if let Some(pid) = current_pid() {
                                    let _ = crate::signal::send_signal_kernel_thread(
                                        pid,
                                        crate::signal::Signal::SIGPIPE,
                                    );
                                }
                            }
                            return Err(e);
                        }
                    }
                }
                let mut admitted =
                    mm::AdmittedVec::try_zeroed(mm::HeapClass::SocketPayload, data.len())
                        .map_err(|_| SyscallError::ENOMEM)?;
                admitted.as_mut_slice().copy_from_slice(data);
                let res = crate::unix_socket::send_unix_message_with_deadline(
                    sock,
                    None,
                    admitted,
                    mm::AdmittedVec::new(mm::HeapClass::SocketPayload),
                    *cred,
                    send_deadline,
                );
                if matches!(res, Err(SyscallError::EPIPE)) {
                    if let Some(pid) = current_pid() {
                        let _ = crate::signal::send_signal_kernel_thread(
                            pid,
                            crate::signal::Signal::SIGPIPE,
                        );
                    }
                }
                res
            }
            ResolvedSocketFd::Netlink {
                cap_id,
                entry,
                sock,
                ctx,
                ..
            } => {
                if !entry.rights.allows(cap::CapRights::WRITE) {
                    return Err(SyscallError::EACCES);
                }
                let lsm_ctx = sock.lsm_ctx(Some(*cap_id));
                lsm::hook_net_send(ctx, &lsm_ctx, data.len()).map_err(lsm_error_to_syscall)?;
                let caller_pid = netlink_sock::caller_ns_tgid();
                let caps = crate::netlink::NetlinkCallerCaps::from_current_process_for_socket(sock);
                crate::netlink::handle_netlink_send_with_caps(sock, data, caller_pid, caps)
            }
            ResolvedSocketFd::Packet {
                cap_id,
                entry,
                sock,
                ctx,
                ..
            } => {
                if !entry.rights.allows(cap::CapRights::WRITE) {
                    return Err(SyscallError::EACCES);
                }
                let lsm_ctx = sock.lsm_ctx(Some(*cap_id));
                lsm::hook_net_send(ctx, &lsm_ctx, data.len()).map_err(lsm_error_to_syscall)?;
                packet_sock::send_packet_buffer(sock, data, core::ptr::null(), 0)
            }
            ResolvedSocketFd::Vsock(vsock) => {
                if !vsock.rights.allows(cap::CapRights::WRITE) {
                    return Err(SyscallError::EACCES);
                }
                let flags = if nonblock_override { MSG_DONTWAIT } else { 0 };
                super::vsock_sock::sys_vsock_send_slice(vsock, data, flags)
            }
        }
    }

    /// Transactionally receive up to `buf.len()` bytes from this pinned socket
    /// and deliver them to non-blocking `on_data(&[u8]) -> Result<consumed, SyscallError>`.
    ///
    /// - For TCP: copies into `buf` and **drops `sock.tcp.lock()`** before
    ///   invoking `on_data`, draining ONLY `consumed` bytes (0 on `Err`).
    /// - For AF_UNIX: stages under `begin_unix_recv` (no spinlock held), requires
    ///   full atomic consumption (`consumed == data.len()`) on `Ok`, or rolls
    ///   back with 0 bytes consumed on `Err`.
    ///
    /// Callers MUST ensure `on_data` is strictly non-blocking and does NOT
    /// deliver signals (`SIGPIPE` must be delivered by the caller AFTER this
    /// method returns).
    pub(super) fn recv_kernel_slice_with_commit<F>(
        &self,
        buf: &mut [u8],
        nonblock_override: bool,
        mut on_data: F,
    ) -> Result<usize, SyscallError>
    where
        F: FnMut(&[u8]) -> Result<usize, SyscallError>,
    {
        if buf.is_empty() {
            return Ok(0);
        }
        match self {
            ResolvedSocketFd::Inet {
                cap_id,
                entry,
                socket,
                nonblock,
                ctx,
            } => {
                if !entry.rights.allows(cap::CapRights::READ) {
                    return Err(SyscallError::EACCES);
                }
                let is_tcp = socket.ty == net::SocketType::Stream
                    && socket.proto == net::SocketProtocol::Tcp;
                if !is_tcp {
                    return Err(SyscallError::EOPNOTSUPP);
                }
                let flags = if nonblock_override { MSG_DONTWAIT } else { 0 };
                let (timeout, has_rcvtimeo) =
                    resolve_recv_timeout(socket, *nonblock || nonblock_override, flags);
                net::socket_table()
                    .tcp_recv_with_unlocked_partial_commit(
                        socket,
                        ctx,
                        *cap_id,
                        buf,
                        timeout,
                        |data| {
                            if data.is_empty() {
                                return Ok(0);
                            }
                            on_data(data)
                        },
                    )
                    .map_err(|error| match error {
                        net::RecvTransactionError::Socket(net::SocketError::Timeout)
                            if has_rcvtimeo =>
                        {
                            SyscallError::EAGAIN
                        }
                        net::RecvTransactionError::Socket(e) => socket_error_to_syscall(e),
                        net::RecvTransactionError::Commit(e) => e,
                    })
            }
            ResolvedSocketFd::Unix {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
                cred: _,
            } => {
                if !entry.rights.allows(cap::CapRights::READ) {
                    return Err(SyscallError::EACCES);
                }
                let max_len = buf.len();
                let lsm_ctx = sock.lsm_ctx(Some(*cap_id));
                lsm::hook_net_recv(ctx, &lsm_ctx, max_len).map_err(lsm_error_to_syscall)?;
                let flags = if nonblock_override { MSG_DONTWAIT } else { 0 };
                let timeout = unix_sock::resolve_unix_timeout(
                    sock,
                    *nonblock || nonblock_override,
                    flags,
                    false,
                );
                let staged = crate::unix_socket::begin_unix_recv(sock, max_len, false, timeout)?;
                let data = staged.chunk().data.as_slice();
                let n = data.len();
                if n > 0 {
                    match on_data(data) {
                        Ok(consumed) if consumed == n => {}
                        Ok(_) => {
                            crate::unix_socket::rollback_unix_recv(sock, staged);
                            return Err(SyscallError::EAGAIN);
                        }
                        Err(e) => {
                            crate::unix_socket::rollback_unix_recv(sock, staged);
                            return Err(e);
                        }
                    }
                }
                crate::unix_socket::commit_unix_recv(sock, staged);
                Ok(n)
            }
            ResolvedSocketFd::Netlink {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            } => {
                if !entry.rights.allows(cap::CapRights::READ) {
                    return Err(SyscallError::EACCES);
                }
                let lsm_ctx = sock.lsm_ctx(Some(*cap_id));
                lsm::hook_net_recv(ctx, &lsm_ctx, buf.len()).map_err(lsm_error_to_syscall)?;
                let dontwait = *nonblock || nonblock_override;
                netlink_sock::netlink_recv_with_commit_blocking(sock, false, dontwait, |msg, _| {
                    let n = core::cmp::min(buf.len(), msg.len());
                    buf[..n].copy_from_slice(&msg[..n]);
                    on_data(&buf[..n])
                })
            }
            ResolvedSocketFd::Packet {
                cap_id,
                entry,
                sock,
                nonblock,
                ctx,
            } => {
                if !entry.rights.allows(cap::CapRights::READ) {
                    return Err(SyscallError::EACCES);
                }
                let lsm_ctx = sock.lsm_ctx(Some(*cap_id));
                lsm::hook_net_recv(ctx, &lsm_ctx, buf.len()).map_err(lsm_error_to_syscall)?;
                let dontwait = *nonblock || nonblock_override;
                packet_sock::packet_recv_with_commit_blocking(
                    sock,
                    buf,
                    false,
                    dontwait,
                    |slice, _, _| on_data(slice),
                )
            }
            ResolvedSocketFd::Vsock(vsock) => {
                if !vsock.rights.allows(cap::CapRights::READ) {
                    return Err(SyscallError::EACCES);
                }
                let flags = if nonblock_override { MSG_DONTWAIT } else { 0 };
                super::vsock_sock::sys_vsock_recv_with_partial_commit(
                    vsock,
                    buf.len(),
                    flags,
                    &mut |chunk: &[u8]| {
                        let n = chunk.len().min(buf.len());
                        buf[..n].copy_from_slice(&chunk[..n]);
                        on_data(&buf[..n])
                    },
                )
            }
        }
    }
}

/// Resolve an interface name inside `ns_id` to its `ifindex`. Returns `ENODEV`
/// if no matching interface exists in `ns_id`.
fn resolve_ifname_in_ns(ns_id: u64, name: &str) -> Result<u32, SyscallError> {
    if name == "lo" {
        return Ok(net::IFINDEX_LO);
    }
    if name == "eth0" {
        let has_eth0 =
            crate::net_namespace::lookup_net_ns(ns_id).is_some_and(|ns| ns.has_physical_eth0());
        return if has_eth0 {
            Ok(net::IFINDEX_ETH0)
        } else {
            Err(SyscallError::ENODEV)
        };
    }
    if let Ok(v) = net::veth::lookup_veth_by_name(ns_id, name) {
        return Ok(v.ifindex);
    }
    if let Ok(b) = net::bridge::lookup_bridge_by_name(ns_id, name) {
        return Ok(b.ifindex);
    }
    if let Ok(t) = net::tuntap::lookup_tuntap_by_name(ns_id, name) {
        return Ok(t.ifindex);
    }
    if let Ok(v) = net::vlan::lookup_vlan_by_name(ns_id, name) {
        return Ok(v.ifindex);
    }
    Err(SyscallError::ENODEV)
}

/// Apply decoded `SO_BINDTODEVICE` option bytes (`#529`): empty or NUL-leading
/// clears cleanly, unknown names fail with `ENODEV`, and valid interface names
/// fail closed with `ENOPROTOOPT` until data paths enforce device binding.
fn apply_so_bindtodevice_bytes(
    socket: &net::SocketState,
    opt_bytes: &[u8],
) -> Result<usize, SyscallError> {
    let nul_pos = opt_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(opt_bytes.len());
    if nul_pos == 0 {
        socket
            .set_bind_device(0, b"")
            .map_err(|_| SyscallError::ENOPROTOOPT)?;
        return Ok(0);
    }
    let name = core::str::from_utf8(&opt_bytes[..nul_pos]).map_err(|_| SyscallError::ENODEV)?;
    let ifindex = resolve_ifname_in_ns(socket.net_ns_id.0, name)?;
    // Do not acknowledge an interface restriction until the data
    // paths enforce it. Preserve name lookup and capability errors.
    socket
        .set_bind_device(ifindex, &opt_bytes[..nul_pos])
        .map_err(|_| SyscallError::ENOPROTOOPT)?;
    Ok(0)
}

/// Resolve an interface index inside `ns_id` to its primary IPv4 address (or
/// `0.0.0.0` if up/existing without an assigned IPv4 address). Returns `ENODEV`
/// if `ifindex` does not exist in `ns_id`.
fn resolve_ifindex_primary_ip_in_ns(
    ns_id: u64,
    ifindex: u32,
) -> Result<net::Ipv4Addr, SyscallError> {
    if ifindex == net::IFINDEX_LO {
        return Ok(net::Ipv4Addr::LOCALHOST);
    }
    if ifindex == net::IFINDEX_ETH0 {
        let Some(ns) = crate::net_namespace::lookup_net_ns(ns_id) else {
            return Err(SyscallError::ENODEV);
        };
        if !ns.has_physical_eth0() {
            return Err(SyscallError::ENODEV);
        }
        let ip = if ns_id == 0 {
            net::network_config().our_ip
        } else {
            ns.net_config()
                .map(|c| c.our_ip)
                .unwrap_or(net::Ipv4Addr::UNSPECIFIED)
        };
        return Ok(ip);
    }
    if net::veth::is_veth_ifindex(ifindex) {
        let v =
            net::veth::lookup_veth_by_index(ns_id, ifindex).map_err(|_| SyscallError::ENODEV)?;
        return Ok(v
            .addrs
            .first()
            .map(|a| a.addr)
            .unwrap_or(net::Ipv4Addr::UNSPECIFIED));
    }
    if net::bridge::is_bridge_ifindex(ifindex) {
        let b = net::bridge::lookup_bridge_by_index(ns_id, ifindex)
            .map_err(|_| SyscallError::ENODEV)?;
        return Ok(b
            .addrs
            .first()
            .map(|a| a.addr)
            .unwrap_or(net::Ipv4Addr::UNSPECIFIED));
    }
    if net::tuntap::is_tuntap_ifindex(ifindex) {
        let t = net::tuntap::lookup_tuntap_by_index(ns_id, ifindex)
            .map_err(|_| SyscallError::ENODEV)?;
        return Ok(t
            .addrs
            .first()
            .map(|a| a.addr)
            .unwrap_or(net::Ipv4Addr::UNSPECIFIED));
    }
    if net::vlan::is_vlan_ifindex(ifindex) {
        let v =
            net::vlan::lookup_vlan_by_index(ns_id, ifindex).map_err(|_| SyscallError::ENODEV)?;
        return Ok(v.primary_ip().unwrap_or(net::Ipv4Addr::UNSPECIFIED));
    }
    Err(SyscallError::ENODEV)
}

/// Resolve an IPv4 address (`0.0.0.0` = default interface, or a local interface
/// IP in `ns_id`) to its canonical interface index within `ns_id`.
fn resolve_local_ip_ifindex_in_ns(ns_id: u64, ip: net::Ipv4Addr) -> Option<u32> {
    let eth0_cfg = if ns_id == 0 {
        crate::net_namespace::ROOT_NET_NAMESPACE
            .has_physical_eth0()
            .then(net::network_config)
    } else {
        crate::net_namespace::lookup_net_ns(ns_id)
            .and_then(|ns| ns.has_physical_eth0().then(|| ns.net_config()).flatten())
    };
    if ip.is_unspecified() {
        return Some(if eth0_cfg.is_some() {
            net::IFINDEX_ETH0
        } else {
            net::IFINDEX_LO
        });
    }
    if ip.is_loopback() {
        return Some(net::IFINDEX_LO);
    }
    if eth0_cfg.is_some_and(|c| c.our_ip == ip) {
        return Some(net::IFINDEX_ETH0);
    }
    if let Ok(veths) = net::veth::list_veth_links(ns_id) {
        for v in veths.iter() {
            if v.addrs.iter().any(|a| a.addr == ip) {
                return Some(v.ifindex);
            }
        }
    }
    if let Ok(bridges) = net::bridge::list_bridges(ns_id) {
        for b in bridges.iter() {
            if b.addrs.iter().any(|a| a.addr == ip) {
                return Some(b.ifindex);
            }
        }
    }
    if let Ok(tuntaps) = net::tuntap::list_tuntap_links(ns_id) {
        for t in tuntaps.iter() {
            if t.addrs.iter().any(|a| a.addr == ip) {
                return Some(t.ifindex);
            }
        }
    }
    if let Ok(vlans) = net::vlan::list_vlans_in_ns(ns_id) {
        for v in vlans.iter() {
            if v.addrs[..v.addr_count]
                .iter()
                .flatten()
                .any(|a| a.addr == ip)
            {
                return Some(v.ifindex);
            }
        }
    }
    None
}

/// Byte length of one `MSG_ERRQUEUE` `SO_EE_ORIGIN_ZEROCOPY` control message
/// (`sizeof(cmsghdr) + sizeof(sock_extended_err) = 16 + 16 = 32` bytes).
pub(super) const ZEROCOPY_ERRQUEUE_CMSG_LEN: usize =
    core::mem::size_of::<CMsgHdr>() + core::mem::size_of::<SockExtendedErr>();

/// Serialize a [`net::ZeroCopyNotification`] into the exact Linux x86_64
/// `cmsghdr + sock_extended_err` ABI buffer for `recvmsg(MSG_ERRQUEUE)`.
pub(super) fn encode_zerocopy_errqueue_cmsg(
    domain: net::SocketDomain,
    notif: net::ZeroCopyNotification,
) -> [u8; ZEROCOPY_ERRQUEUE_CMSG_LEN] {
    let (level, cmsg_type) = match domain {
        net::SocketDomain::Inet6 => (IPPROTO_IPV6, IPV6_RECVERR),
        net::SocketDomain::Inet4 => (IPPROTO_IP, IP_RECVERR),
    };
    let mut out = [0u8; ZEROCOPY_ERRQUEUE_CMSG_LEN];
    out[0..8].copy_from_slice(&ZEROCOPY_ERRQUEUE_CMSG_LEN.to_ne_bytes());
    out[8..12].copy_from_slice(&level.to_ne_bytes());
    out[12..16].copy_from_slice(&cmsg_type.to_ne_bytes());
    // sock_extended_err: ee_errno=0, ee_origin=SO_EE_ORIGIN_ZEROCOPY, ee_type=0,
    // ee_code=SO_EE_CODE_ZEROCOPY_COPIED (if copied), ee_pad=0, ee_info=lo, ee_data=hi.
    out[16..20].copy_from_slice(&0u32.to_ne_bytes());
    out[20] = SO_EE_ORIGIN_ZEROCOPY;
    out[21] = 0;
    out[22] = if notif.copied {
        SO_EE_CODE_ZEROCOPY_COPIED
    } else {
        0
    };
    out[23] = 0;
    out[24..28].copy_from_slice(&notif.lo.to_ne_bytes());
    out[28..32].copy_from_slice(&notif.hi.to_ne_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sockaddr_input_lengths_checked_before_user_pointers() {
        for len in [129, i32::MAX as u32, i32::MIN as u32, u32::MAX] {
            assert_eq!(
                read_sockaddr_in(core::ptr::null(), len).err(),
                Some(SyscallError::EINVAL)
            );
            assert_eq!(
                read_sockaddr_in6(core::ptr::null(), len).err(),
                Some(SyscallError::EINVAL)
            );
        }
        assert_eq!(
            read_sockaddr_in(core::ptr::null(), 128).err(),
            Some(SyscallError::EFAULT)
        );
        assert_eq!(
            read_sockaddr_in6(core::ptr::null(), 128).err(),
            Some(SyscallError::EFAULT)
        );
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn issue915_udp_loopback_then_veth_preserves_wildcard_and_reply_port() {
        use crate::net_namespace::{NetNamespace, ROOT_NET_NAMESPACE};
        use net::Ipv4Addr;

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        register_netns_device_hooks();
        let client_ns = NetNamespace::new_child(ROOT_NET_NAMESPACE.clone()).unwrap();
        let server_ns = NetNamespace::new_child(ROOT_NET_NAMESPACE.clone()).unwrap();
        let (a, b) =
            net::veth::create_veth_pair(client_ns.id().0, "udp915a", server_ns.id().0, "udp915b")
                .unwrap();
        let client_ip = Ipv4Addr([10, 91, 5, 1]);
        let server_ip = Ipv4Addr([10, 91, 5, 2]);
        let port = 19_150;
        for (ns, ifindex, ip) in [(&client_ns, a, client_ip), (&server_ns, b, server_ip)] {
            net::veth::set_veth_flags(ns.id().0, ifindex, net::IFF_UP, net::IFF_UP).unwrap();
            net::veth::add_veth_ipv4(ns.id().0, ifindex, ip, 24).unwrap();
            ns.add_v4_route(net::Ipv4RouteEntry {
                dst: Ipv4Addr([10, 91, 5, 0]),
                prefix_len: 24,
                gateway: None,
                ifindex,
                metric: 0,
                flags: net::RTF_UP,
            })
            .unwrap();
            net::try_firewall_table_for_ns(ns.id().0)
                .expect("namespace firewall")
                .apply_control_command("allow udp dport 19150")
                .unwrap();
        }

        let ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let label = net::SocketLabel {
            creator: ctx,
            secmark: 0,
        };
        let table = net::socket_table();
        let cap = cap::CapId::INVALID;
        let client = table.create_udp_socket(label, client_ns.id()).unwrap();
        let server = table.create_udp_socket(label, server_ns.id()).unwrap();
        // An address on the peer veth belongs to a different namespace.
        assert_eq!(
            table
                .bind_udp(
                    &server,
                    &ctx,
                    cap,
                    client_ip,
                    Some(port),
                    false,
                    net::BindCharge::Explicit
                )
                .map_err(socket_error_to_syscall),
            Err(SyscallError::EADDRNOTAVAIL),
        );
        table
            .bind_udp(
                &server,
                &ctx,
                cap,
                server_ip,
                Some(port),
                false,
                net::BindCharge::Explicit,
            )
            .unwrap();
        assert_eq!(
            send_udp_payload(&client, &ctx, cap, Ipv4Addr::LOCALHOST, port, b"lo"),
            Ok(2)
        );
        let local_port = client.local_port().unwrap();
        assert_eq!(client.local_ip(), Some(Ipv4Addr::UNSPECIFIED.0));
        assert_eq!(
            send_udp_payload(&client, &ctx, cap, server_ip, port, b"out"),
            Ok(3)
        );
        assert_eq!(client.local_port(), Some(local_port));
        assert_eq!(client.local_ip(), Some(Ipv4Addr::UNSPECIFIED.0));
        let check = |sock: &net::SocketArc, src: Ipv4Addr, sport, data: &[u8]| {
            table
                .recv_from_udp_with_commit(sock, &ctx, cap, Some(0), |packet| {
                    assert_eq!((packet.src_ip, packet.src_port), (src, sport));
                    assert_eq!(packet.payload(), data);
                    Ok::<_, ()>(data.len())
                })
                .unwrap();
        };
        check(&server, client_ip, local_port, b"out");
        assert_eq!(
            send_udp_payload(&server, &ctx, cap, client_ip, local_port, b"reply"),
            Ok(5)
        );
        check(&client, server_ip, port, b"reply");
        table.close(server.id);
        table.close(client.id);
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn issue915_process_bind_zero_is_explicit_and_rejects_foreign_ipv4() {
        use crate::process::{self, Process, ProcessNameSnapshot};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let [pid] = process::reserve_test_pids();
        let name = ProcessNameSnapshot::from_parts("bind915", "");
        let proc = Process::try_new_pcb(pid, 0, name, 120).unwrap();
        struct RestorePid(ProcessId, Option<ProcessId>, ProcessArc);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        process::insert_process_for_test(pid, proc.clone());
        let _restore = RestorePid(pid, current_pid(), proc.clone());
        process::set_current_pid(Some(pid));
        let fd = sys_socket(AF_INET as i32, net::SocketType::SOCK_STREAM as i32, 0).unwrap() as i32;
        let bind = |ip: net::Ipv4Addr| {
            sys_bind_for_process(&proc, fd, 1, 16, &mut |_, raw| {
                raw[..2].copy_from_slice(&(AF_INET as u16).to_ne_bytes());
                raw[4..8].copy_from_slice(&ip.0);
                Ok(())
            })
        };
        assert_eq!(
            bind(net::Ipv4Addr([192, 0, 2, 99])),
            Err(SyscallError::EADDRNOTAVAIL)
        );
        assert_eq!(bind(net::Ipv4Addr::LOCALHOST), Ok(0));
        let ResolvedSocketMeta::Inet { socket, .. } =
            resolve_socket_meta_fd(fd, Some(&proc), false).unwrap()
        else {
            panic!("INET descriptor expected")
        };
        let port = socket.local_port().unwrap();
        assert_ne!(port, 0);
        let table = net::socket_table();
        let ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let _pending = table
            .connect(
                &socket,
                &ctx,
                cap::CapId::INVALID,
                net::Ipv4Addr::UNSPECIFIED,
                net::Ipv4Addr::LOCALHOST,
                19_151,
                Some(0),
            )
            .unwrap();
        table.abort_tcp_connect(&socket);
        assert_eq!(socket.local_port(), Some(port));
        drop(proc.lock().remove_fd(fd));
    }

    #[test]
    fn so_sndlowat_read_only_int_contract() {
        use SyscallError::{EFAULT, EINVAL, ENOPROTOOPT};

        assert_eq!(SO_SNDLOWAT, 19);
        assert!(is_fast_setsockopt_option(SOL_SOCKET, SO_SNDLOWAT));
        assert!(is_fast_getsockopt_option(SOL_SOCKET, SO_SNDLOWAT));
        assert!(!is_fast_setsockopt_option(IPPROTO_IPV6, SO_SNDLOWAT));
        assert!(!is_fast_getsockopt_option(IPPROTO_IPV6, SO_SNDLOWAT));
        for len in [0, 1, 3, i32::MIN as u32, u32::MAX] {
            assert_eq!(reject_sndlowat_option(len, || unreachable!()), Err(EINVAL));
        }
        for len in [4, 8] {
            for value in [0, 1, -1, i32::MAX] {
                assert_eq!(reject_sndlowat_option(len, || Ok(value)), Err(ENOPROTOOPT));
            }
            assert_eq!(reject_sndlowat_option(len, || Err(EFAULT)), Err(EFAULT));
        }
        assert_eq!(validate_getsockopt_optlen(u32::MAX), Err(EINVAL));
        assert_eq!(get_sndlowat_option(4, |_| Err(EFAULT)), Err(EFAULT));
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn so_sndlowat_inet_and_raw_descriptor_dispatch() {
        use crate::process::{self, Process, ProcessNameSnapshot};
        use SyscallError::{EBADF, EFAULT, EINVAL, ENOPROTOOPT};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let [pid] = process::reserve_test_pids();
        let name = ProcessNameSnapshot::from_parts("so-sndlowat", "");
        let proc = Process::try_new_pcb(pid, 0, name, 120).expect("test process");
        struct RestorePid(ProcessId, Option<ProcessId>, ProcessArc);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        process::insert_process_for_test(pid, proc.clone());
        let _restore = RestorePid(pid, current_pid(), proc.clone());
        process::set_current_pid(Some(pid));
        proc.lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.cap_effective = 1u64 << process::CAP_NET_RAW;
                c.cap_permitted = c.cap_effective;
            });

        let inet = |fd| match resolve_socket_meta_fd(fd, Some(&proc), false).unwrap() {
            ResolvedSocketMeta::Inet { socket, .. } => socket,
            ResolvedSocketMeta::Unix { .. } => unreachable!(),
        };
        let packet = |fd| {
            let (cap, id, _) = try_packet_handle_from_fd(fd).unwrap().unwrap();
            resolve_packet_socket(cap, id).unwrap().1
        };
        let set =
            |fd, value, len| sys_setsockopt(fd, SOL_SOCKET, SO_SNDLOWAT, value, len, Some(&proc));
        let get_null = |fd| {
            sys_getsockopt(
                fd,
                SOL_SOCKET,
                SO_SNDLOWAT,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                Some(&proc),
            )
        };
        assert_eq!(set(-1, core::ptr::null(), 0), Err(EBADF));
        assert_eq!(get_null(-1), Err(EBADF));

        // Hosted processes lack an active user CR3. Exercise real descriptors,
        // substituting the writer only after option dispatch.
        for (domain, ty, protocol) in [
            (AF_INET, net::SocketType::SOCK_DGRAM, 0),
            (AF_INET, net::SocketType::SOCK_STREAM, 0),
            (AF_INET6, net::SocketType::SOCK_DGRAM, 0),
            (AF_INET6, net::SocketType::SOCK_STREAM, 0),
            (AF_INET, 3, net::packet_sock::IPPROTO_RAW as i32),
        ] {
            let fd = sys_socket(domain as i32, ty as i32, protocol).unwrap() as i32;
            let alias = sys_dup(fd, Some(&proc)).unwrap() as i32;
            if protocol != 0 {
                packet(fd).set_broadcast(true);
                packet(fd).linger.set(true, 37);
            } else {
                inet(fd).set_broadcast(true);
                inet(fd).linger().set(true, 37);
            }
            let bytes = 0i32.to_ne_bytes();
            for len in [0, 1, 3, u32::MAX] {
                assert_eq!(set(fd, bytes.as_ptr(), len), Err(EINVAL));
                assert_eq!(set(fd, core::ptr::null(), len), Err(EINVAL));
            }
            for len in [4, 8] {
                assert_eq!(set(fd, core::ptr::null(), len), Err(EFAULT));
            }
            assert_eq!(get_null(fd), Err(EFAULT));
            let original = proc.lock().remove_fd(fd);
            drop(original);

            for len in [0usize, 1, 2, 3, 4, 8] {
                let check = |data: &[u8]| {
                    assert_eq!(data, &1i32.to_ne_bytes()[..len.min(4)]);
                    Ok(data.len())
                };
                let expected = Ok(len.min(4));
                if protocol != 0 {
                    assert_eq!(
                        dispatch_packet_getsockopt(
                            &packet(alias),
                            SOL_SOCKET,
                            SO_SNDLOWAT,
                            len,
                            len == 0,
                            check
                        ),
                        expected
                    );
                } else {
                    let socket = inet(alias);
                    assert_eq!(
                        dispatch_inet_getsockopt(
                            &socket,
                            SOL_SOCKET,
                            SO_SNDLOWAT,
                            len as u32,
                            check
                        ),
                        expected
                    );
                    assert_eq!(
                        dispatch_fast_inet_getsockopt(
                            &socket,
                            SOL_SOCKET,
                            SO_SNDLOWAT,
                            len as u32,
                            check
                        ),
                        Some(expected)
                    );
                }
            }
            if protocol != 0 {
                let socket = packet(alias);
                assert!(socket.broadcast());
                assert_eq!(socket.linger.get(), (true, 37));
                assert_eq!(
                    dispatch_packet_getsockopt(
                        &socket,
                        SOL_SOCKET,
                        SO_SNDLOWAT,
                        1,
                        true,
                        |_| unreachable!()
                    ),
                    Err(EFAULT)
                );
            } else {
                let socket = inet(alias);
                assert!(socket.broadcast());
                assert_eq!(socket.linger().get(), (true, 37));
                if domain == AF_INET6 {
                    // IPV6_MULTICAST_LOOP is also option 19.
                    socket.set_ipv6_multicast_loop(false);
                    assert_eq!(
                        dispatch_inet_getsockopt(&socket, IPPROTO_IPV6, SO_SNDLOWAT, 4, |data| {
                            assert_eq!(data, &0i32.to_ne_bytes());
                            Ok(0)
                        }),
                        Ok(0)
                    );
                }
            }
            let duplicate = proc.lock().remove_fd(alias);
            drop(duplicate);
        }

        // AF_PACKET shares the raw dispatcher but remains outside this option.
        let fd = sys_socket(AF_PACKET as i32, 3, 0).unwrap() as i32;
        assert_eq!(set(fd, core::ptr::null(), 4), Err(ENOPROTOOPT));
        assert_eq!(
            dispatch_packet_getsockopt(
                &packet(fd),
                SOL_SOCKET,
                SO_SNDLOWAT,
                4,
                true,
                |_| unreachable!()
            ),
            Err(ENOPROTOOPT)
        );
        let desc = proc.lock().remove_fd(fd);
        drop(desc);
    }

    #[test]
    fn so_linger_signed_timeout_and_copy_contract() {
        let linger = net::socket::SocketLinger::default();
        assert_eq!(linger.get(), (false, 0));
        let set = |onoff: i32, seconds: i32| {
            set_linger_option(&linger, 16, |bytes| {
                assert_eq!(bytes.len(), 8);
                bytes[..4].copy_from_slice(&onoff.to_ne_bytes());
                bytes[4..].copy_from_slice(&seconds.to_ne_bytes());
                Ok(())
            })
        };
        assert_eq!(set(-2, 23), Ok(0));
        assert_eq!(linger.get(), (true, 23));
        assert_eq!(set(0, 91), Ok(0));
        assert_eq!(linger.get(), (false, 23));
        assert_eq!(set(1, 0), Ok(0));
        assert_eq!(linger.get(), (true, 0));
        assert_eq!(set(1, i32::MAX), Ok(0));
        assert_eq!(linger.get(), (true, i32::MAX));
        for seconds in [-1, i32::MIN] {
            assert_eq!(set(1, seconds), Ok(0));
            assert_eq!(linger.get(), (true, (i64::MAX / 1_000) as i32));
        }
        let before = linger.get();
        for len in 4..8 {
            assert_eq!(
                set_linger_option(&linger, len, |bytes| {
                    assert_eq!(bytes.len(), 4);
                    Ok(())
                }),
                Err(SyscallError::EINVAL)
            );
        }
        assert_eq!(
            set_linger_option(&linger, 8, |bytes| {
                bytes[..4].fill(0);
                Err(SyscallError::EFAULT)
            }),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(linger.get(), before);
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn so_linger_inet_and_raw_descriptor_dispatch() {
        use crate::process::{self, Process, ProcessNameSnapshot, PROCESS_TABLE};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let [pid] = process::reserve_test_pids();
        struct RestorePid(ProcessId, Option<ProcessId>);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                let removed = PROCESS_TABLE.lock()[self.0].take();
                drop(removed);
            }
        }
        let _restore = RestorePid(pid, current_pid());
        let name = ProcessNameSnapshot::from_parts("so-linger", "");
        let proc = Process::try_new_pcb(pid, 0, name, 120).expect("test process");
        PROCESS_TABLE.lock()[pid] = Some(proc.clone());
        process::set_current_pid(Some(pid));
        proc.lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.cap_effective = 1u64 << process::CAP_NET_RAW;
                c.cap_permitted = c.cap_effective;
            });

        assert_eq!(SO_LINGER, 13);
        assert!(is_fast_setsockopt_option(SOL_SOCKET, SO_LINGER));
        assert!(is_fast_getsockopt_option(SOL_SOCKET, SO_LINGER));
        assert_eq!(
            validate_getsockopt_optlen(u32::MAX),
            Err(SyscallError::EINVAL)
        );

        // Hosted processes have no active user CR3. Exercise real descriptors
        // and option dispatch, substituting only the successful user copies.
        let set = |linger: &net::socket::SocketLinger| {
            assert_eq!(linger.get(), (false, 0));
            set_linger_option(linger, 8, |bytes| {
                bytes[..4].copy_from_slice(&(-7i32).to_ne_bytes());
                bytes[4..].copy_from_slice(&0x12345678i32.to_ne_bytes());
                Ok(())
            })
            .unwrap();
        };
        let inet = |fd| match resolve_socket_meta_fd(fd, Some(&proc), false).unwrap() {
            ResolvedSocketMeta::Inet { socket, .. } => socket,
            ResolvedSocketMeta::Unix { .. } => unreachable!(),
        };
        let raw = |fd| {
            let (cap, id, _) = try_packet_handle_from_fd(fd).unwrap().unwrap();
            resolve_packet_socket(cap, id).unwrap().1
        };
        for (domain, ty, protocol) in [
            (AF_INET, net::SocketType::SOCK_DGRAM, 0),
            (AF_INET, net::SocketType::SOCK_STREAM, 0),
            (AF_INET6, net::SocketType::SOCK_DGRAM, 0),
            (AF_INET6, net::SocketType::SOCK_STREAM, 0),
            (AF_INET, 3, net::packet_sock::IPPROTO_RAW as i32),
        ] {
            let fd = sys_socket(domain as i32, ty as i32, protocol).unwrap() as i32;
            let alias = sys_dup(fd, Some(&proc)).unwrap() as i32;
            if protocol != 0 {
                set(&raw(fd).linger);
            } else {
                set(inet(fd).linger());
                if ty == net::SocketType::SOCK_STREAM {
                    assert_eq!(inet(fd).tcp_linger2(), 60);
                }
            }
            for (len, error) in [
                (3, SyscallError::EINVAL),
                (7, SyscallError::EFAULT),
                (u32::MAX, SyscallError::EINVAL),
                (8, SyscallError::EFAULT),
            ] {
                assert_eq!(
                    sys_setsockopt(
                        fd,
                        SOL_SOCKET,
                        SO_LINGER,
                        core::ptr::null(),
                        len,
                        Some(&proc)
                    ),
                    Err(error)
                );
            }
            assert_eq!(
                sys_getsockopt(
                    fd,
                    SOL_SOCKET,
                    SO_LINGER,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    Some(&proc)
                ),
                Err(SyscallError::EFAULT)
            );
            let original = proc.lock().remove_fd(fd);
            drop(original);

            for len in [0usize, 1, 4, 7, 8, 16] {
                let mut expected = [0u8; 8];
                expected[..4].copy_from_slice(&1i32.to_ne_bytes());
                expected[4..].copy_from_slice(&0x12345678i32.to_ne_bytes());
                let check = |data: &[u8]| {
                    assert_eq!(data, &expected[..len.min(8)]);
                    Ok(data.len())
                };
                let result = if protocol != 0 {
                    dispatch_packet_getsockopt(
                        &raw(alias),
                        SOL_SOCKET,
                        SO_LINGER,
                        len,
                        len == 0,
                        check,
                    )
                } else {
                    dispatch_inet_getsockopt(&inet(alias), SOL_SOCKET, SO_LINGER, len as u32, check)
                };
                assert_eq!(result, Ok(len.min(8)));
            }
            if protocol != 0 {
                assert_eq!(
                    dispatch_packet_getsockopt(
                        &raw(alias),
                        SOL_SOCKET,
                        SO_LINGER,
                        1,
                        true,
                        |_| unreachable!()
                    ),
                    Err(SyscallError::EFAULT)
                );
            }
            let duplicate = proc.lock().remove_fd(alias);
            drop(duplicate);
        }
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn so_bindtodevice_syscall_preserves_eperm_enodev_clear_and_rejects_with_enoprotoopt() {
        use crate::process::{self, Process, ProcessNameSnapshot};
        use SyscallError::{EFAULT, ENODEV, ENOPROTOOPT, EPERM};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let [pid] = process::reserve_test_pids();
        let name = ProcessNameSnapshot::from_parts("so-binddev", "");
        let proc = Process::try_new_pcb(pid, 0, name, 120).expect("test process");
        struct RestorePid(ProcessId, Option<ProcessId>, ProcessArc);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        process::insert_process_for_test(pid, proc.clone());
        let _restore = RestorePid(pid, current_pid(), proc.clone());
        process::set_current_pid(Some(pid));

        let fd = sys_socket(AF_INET as i32, net::SocketType::SOCK_DGRAM as i32, 0).unwrap() as i32;
        let socket = match resolve_socket_meta_fd(fd, Some(&proc), false).unwrap() {
            ResolvedSocketMeta::Inet { socket, .. } => socket,
            _ => unreachable!(),
        };

        // 1. Unprivileged process without CAP_NET_RAW fails with EPERM before optval inspection.
        proc.lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.euid = 1000;
                c.uid = 1000;
                c.cap_effective = 0;
                c.cap_permitted = 0;
            });
        assert_eq!(
            sys_setsockopt(
                fd,
                SOL_SOCKET,
                SO_BINDTODEVICE,
                core::ptr::null(),
                0,
                Some(&proc)
            ),
            Err(EPERM)
        );

        // 2. Grant CAP_NET_RAW: optlen == 0 succeeds, NULL with optlen > 0 -> EFAULT.
        proc.lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.cap_effective = 1u64 << process::CAP_NET_RAW;
                c.cap_permitted = c.cap_effective;
            });
        assert_eq!(
            sys_setsockopt(
                fd,
                SOL_SOCKET,
                SO_BINDTODEVICE,
                core::ptr::null(),
                0,
                Some(&proc)
            ),
            Ok(0)
        );
        assert_eq!(
            sys_setsockopt(
                fd,
                SOL_SOCKET,
                SO_BINDTODEVICE,
                core::ptr::null(),
                4,
                Some(&proc)
            ),
            Err(EFAULT)
        );

        // 3. Decoded option bytes: leading NUL clears cleanly, unknown device -> ENODEV,
        //    existing "lo" -> fail-closed ENOPROTOOPT while keeping getsockopt len 0.
        assert_eq!(apply_so_bindtodevice_bytes(&socket, b"\0"), Ok(0));
        assert_eq!(
            apply_so_bindtodevice_bytes(&socket, b"no_such_dev0\0"),
            Err(ENODEV)
        );
        assert_eq!(
            apply_so_bindtodevice_bytes(&socket, b"lo\0"),
            Err(ENOPROTOOPT)
        );
        assert_eq!(socket.bind_ifindex(), 0);
        assert_eq!(socket.bind_device(), ([0u8; 16], 0));
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn so_broadcast_roundtrips_on_shared_inet_and_raw_sockets() {
        use crate::process::{self, Process, ProcessNameSnapshot};
        use SyscallError::{EFAULT, EINVAL};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let [pid] = process::reserve_test_pids();
        let name = ProcessNameSnapshot::from_parts("so-broadcast", "");
        let proc = Process::try_new_pcb(pid, 0, name, 120).expect("test process");
        struct RestorePid(ProcessId, Option<ProcessId>, ProcessArc);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        process::insert_process_for_test(pid, proc.clone());
        let _restore = RestorePid(pid, current_pid(), proc.clone());
        process::set_current_pid(Some(pid));

        assert_eq!(SO_BROADCAST, 6);
        assert!(is_fast_setsockopt_option(SOL_SOCKET, SO_BROADCAST));
        assert!(is_fast_getsockopt_option(SOL_SOCKET, SO_BROADCAST));
        let udp =
            || sys_socket(AF_INET as i32, net::SocketType::SOCK_DGRAM as i32, 0).unwrap() as i32;
        let fd = udp();
        let dup = sys_dup(fd, Some(&proc)).unwrap() as i32;
        let other = udp();
        let inet = |fd| match resolve_socket_meta_fd(fd, Some(&proc), false).unwrap() {
            ResolvedSocketMeta::Inet { socket, .. } => socket,
            _ => unreachable!(),
        };
        let socket = inet(fd);
        let alias = inet(dup);
        let unrelated = inet(other);
        let check = |sock: &net::SocketState, expected: i32| {
            let mut output = None;
            dispatch_inet_getsockopt(sock, SOL_SOCKET, SO_BROADCAST, 4, |data| {
                output = Some(i32::from_ne_bytes(data.try_into().unwrap()));
                Ok(0)
            })
            .unwrap();
            assert_eq!(output, Some(expected));
        };
        check(&socket, 0);
        // Hosted tests have no guest address space. Supply the decoded integer
        // after the copy, and use the real syscall for pre-copy size errors.
        let invalid_set = |fd| {
            let bytes = 0i32.to_ne_bytes();
            for len in [0, 1, 3, u32::MAX] {
                assert_eq!(
                    sys_setsockopt(
                        fd,
                        SOL_SOCKET,
                        SO_BROADCAST,
                        bytes.as_ptr(),
                        len,
                        Some(&proc)
                    ),
                    Err(EINVAL)
                );
            }
            assert_eq!(
                sys_setsockopt(
                    fd,
                    SOL_SOCKET,
                    SO_BROADCAST,
                    core::ptr::null(),
                    4,
                    Some(&proc)
                ),
                Err(EFAULT)
            );
        };
        for (value, expected) in [(1, 1), (0, 0), (i32::MIN, 1)] {
            set_broadcast_opt(Ok(value), |v| alias.set_broadcast(v)).unwrap();
            check(&socket, expected);
            check(&unrelated, 0);
        }
        invalid_set(fd);
        assert_eq!(
            set_broadcast_opt(Err(EFAULT), |v| socket.set_broadcast(v)),
            Err(EFAULT)
        );
        check(&alias, 1);
        assert!(!socket.reuseaddr());

        // IPv4 raw sockets use the packet option dispatcher, including on dup.
        proc.lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.cap_effective = 1u64 << process::CAP_NET_RAW;
                c.cap_permitted = c.cap_effective;
            });
        let raw =
            sys_socket(AF_INET as i32, 3, net::packet_sock::IPPROTO_RAW as i32).unwrap() as i32;
        let raw_dup = sys_dup(raw, Some(&proc)).unwrap() as i32;
        let packet = |fd| {
            let (cap, id, _) = try_packet_handle_from_fd(fd).unwrap().unwrap();
            resolve_packet_socket(cap, id).unwrap().1
        };
        let raw_sock = packet(raw);
        let raw_alias = packet(raw_dup);
        assert!(!raw_sock.broadcast());
        set_broadcast_opt(Ok(-1), |v| raw_alias.set_broadcast(v)).unwrap();
        invalid_set(raw);
        for len in [0, 1, 3, 4, 8] {
            let mut written = None;
            dispatch_packet_getsockopt(
                &raw_sock,
                SOL_SOCKET,
                SO_BROADCAST,
                len,
                len == 0,
                |data| {
                    assert_eq!(data, &1i32.to_ne_bytes()[..len.min(4)]);
                    written = Some(data.len());
                    Ok(0)
                },
            )
            .unwrap();
            assert_eq!(written, Some(len.min(4)));
        }
        assert_eq!(
            dispatch_packet_getsockopt(
                &raw_sock,
                SOL_SOCKET,
                SO_BROADCAST,
                1,
                true,
                |_| unreachable!()
            ),
            Err(EFAULT)
        );
        set_broadcast_opt(Ok(0), |v| raw_sock.set_broadcast(v)).unwrap();
        assert!(!raw_alias.broadcast());
        check(&socket, 1);

        for fd in [dup, fd, other, raw_dup, raw] {
            let desc = proc.lock().remove_fd(fd);
            drop(desc);
        }
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn legacy_iptables_setsockopt_rejects_before_accessing_optval() {
        use crate::process::{self, Process, ProcessNameSnapshot, PROCESS_TABLE};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let [pid] = process::reserve_test_pids();
        struct RestorePid(ProcessId, Option<ProcessId>);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                let removed = PROCESS_TABLE.lock()[self.0].take();
                drop(removed);
            }
        }
        let _restore = RestorePid(pid, current_pid());
        let name = ProcessNameSnapshot::from_parts("ipt-sockopt", "");
        let proc = Process::try_new_pcb(pid, 0, name, 120).expect("test process");
        PROCESS_TABLE.lock()[pid] = Some(proc.clone());
        process::set_current_pid(Some(pid));

        // Verify unprivileged default fixture has neither CAP_NET_ADMIN nor CAP_NET_RAW.
        assert!(!crate::net_namespace::current_has_net_admin());
        assert!(!crate::net_namespace::current_has_net_raw());

        // Invalid descriptor fails before option dispatch.
        assert_eq!(
            sys_setsockopt(
                999,
                IPPROTO_IP,
                IPT_SO_SET_REPLACE,
                core::ptr::null(),
                96,
                Some(&proc)
            ),
            Err(SyscallError::EBADF)
        );

        let inet_specs = [
            (AF_INET as i32, net::SocketType::SOCK_DGRAM as i32, "v4-udp"),
            (
                AF_INET as i32,
                net::SocketType::SOCK_STREAM as i32,
                "v4-tcp",
            ),
            (
                AF_INET6 as i32,
                net::SocketType::SOCK_DGRAM as i32,
                "v6-udp",
            ),
            (
                AF_INET6 as i32,
                net::SocketType::SOCK_STREAM as i32,
                "v6-tcp",
            ),
        ];

        // Construct a realistic Linux x86_64 DROP ipt_replace payload (header + 3 entries).
        const IPT_REPLACE_HDR_LEN: usize = 96;
        const ENTRY_LEN: usize = 112 + 40;
        let mut drop_payload = [0u8; IPT_REPLACE_HDR_LEN + 3 * ENTRY_LEN];
        drop_payload[..6].copy_from_slice(b"filter");
        drop_payload[32..36].copy_from_slice(&0x0eu32.to_ne_bytes()); // INPUT, FORWARD, OUTPUT
        drop_payload[36..40].copy_from_slice(&3u32.to_ne_bytes());
        drop_payload[40..44].copy_from_slice(&((3 * ENTRY_LEN) as u32).to_ne_bytes());
        drop_payload[84..88].copy_from_slice(&4u32.to_ne_bytes()); // num_counters
        for (i, entry) in drop_payload[IPT_REPLACE_HDR_LEN..]
            .chunks_exact_mut(ENTRY_LEN)
            .enumerate()
        {
            entry[88..90].copy_from_slice(&112u16.to_ne_bytes());
            entry[90..92].copy_from_slice(&(ENTRY_LEN as u16).to_ne_bytes());
            entry[112..114].copy_from_slice(&40u16.to_ne_bytes());
            entry[144..148].copy_from_slice(&(-1i32).to_ne_bytes()); // -NF_DROP - 1
        }

        let mut fds = alloc::vec::Vec::new();
        for (domain, ty, label) in inet_specs {
            let fd = sys_socket(domain, ty, 0).expect(label) as i32;
            let sock_id = resolve_socket_meta_fd(fd, Some(&proc), false)
                .map(|m| match m {
                    ResolvedSocketMeta::Inet { socket, .. } => socket.id,
                    ResolvedSocketMeta::Unix { .. } => unreachable!(),
                })
                .expect("resolved inet socket");
            fds.push((fd, sock_id));

            for option in [IPT_SO_SET_REPLACE, IPT_SO_SET_ADD_COUNTERS] {
                // Negative signed optlen must fail with EINVAL ahead of option dispatch.
                assert_eq!(
                    sys_setsockopt(
                        fd,
                        IPPROTO_IP,
                        option,
                        core::ptr::null(),
                        u32::MAX,
                        Some(&proc),
                    ),
                    Err(SyscallError::EINVAL),
                    "{label}: negative optlen for {option}"
                );
                // Unprivileged caller + null/non-null payload -> ENOPROTOOPT without CAP_NET_ADMIN or usercopy.
                for (ptr, len) in [
                    (core::ptr::null(), 0u32),
                    (core::ptr::null(), 1u32),
                    (core::ptr::null(), 96u32),
                    (drop_payload.as_ptr(), drop_payload.len() as u32),
                ] {
                    assert_eq!(
                        sys_setsockopt(fd, IPPROTO_IP, option, ptr, len, Some(&proc)),
                        Err(SyscallError::ENOPROTOOPT),
                        "{label}: unpriv setsockopt {option} len {len}"
                    );
                }
            }
        }

        // Grant CAP_NET_ADMIN + CAP_NET_RAW to test privileged INET and raw IPv4 (`iptables-legacy`) sockets.
        proc.lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.cap_effective = (1u64 << process::CAP_NET_ADMIN) | (1u64 << process::CAP_NET_RAW);
                c.cap_permitted = c.cap_effective;
            });
        assert!(crate::net_namespace::current_has_net_admin());
        assert!(crate::net_namespace::current_has_net_raw());

        // Privileged INET socket still rejects DROP replacement with ENOPROTOOPT.
        for option in [IPT_SO_SET_REPLACE, IPT_SO_SET_ADD_COUNTERS] {
            assert_eq!(
                sys_setsockopt(
                    fds[0].0,
                    IPPROTO_IP,
                    option,
                    drop_payload.as_ptr(),
                    drop_payload.len() as u32,
                    Some(&proc),
                ),
                Err(SyscallError::ENOPROTOOPT),
                "priv inet setsockopt {option}"
            );
        }

        // Raw IPv4 socket (`socket(AF_INET, SOCK_RAW, IPPROTO_RAW)`), the exact socket type `iptables-legacy` uses.
        let raw_fd = sys_socket(
            AF_INET as i32,
            3, /* SOCK_RAW */
            net::packet_sock::IPPROTO_RAW as i32,
        )
        .expect("raw IPv4 socket") as i32;
        let (_, raw_sock_id, _) = try_packet_handle_from_fd(raw_fd)
            .expect("raw handle lookup")
            .expect("raw socket fd");

        // Test raw socket both with CAP_NET_ADMIN and after dropping CAP_NET_ADMIN.
        for has_admin in [true, false] {
            if !has_admin {
                proc.lock()
                    .shared_credentials()
                    .hosted_mutate_credentials(|c| {
                        c.cap_effective = 1u64 << process::CAP_NET_RAW;
                        c.cap_permitted = c.cap_effective;
                    });
                assert!(!crate::net_namespace::current_has_net_admin());
            }
            for option in [IPT_SO_SET_REPLACE, IPT_SO_SET_ADD_COUNTERS] {
                assert_eq!(
                    sys_setsockopt(
                        raw_fd,
                        IPPROTO_IP,
                        option,
                        core::ptr::null(),
                        u32::MAX,
                        Some(&proc),
                    ),
                    Err(SyscallError::EINVAL),
                    "raw IPv4 negative optlen for {option} (admin={has_admin})"
                );
                for (ptr, len) in [
                    (core::ptr::null(), 0u32),
                    (core::ptr::null(), 1u32),
                    (core::ptr::null(), 96u32),
                    (drop_payload.as_ptr(), drop_payload.len() as u32),
                ] {
                    assert_eq!(
                        sys_setsockopt(raw_fd, IPPROTO_IP, option, ptr, len, Some(&proc)),
                        Err(SyscallError::ENOPROTOOPT),
                        "raw IPv4 setsockopt {option} len {len} (admin={has_admin})"
                    );
                }
            }
        }

        // Fast-path setsockopt whitelist must unconditionally exclude legacy IP options while
        // still matching genuine fast-path options.
        assert!(is_fast_setsockopt_option(SOL_SOCKET, SO_REUSEADDR));
        assert!(is_fast_setsockopt_option(IPPROTO_TCP, TCP_NODELAY));
        for option in [IPT_SO_SET_REPLACE, IPT_SO_SET_ADD_COUNTERS] {
            assert!(
                !is_fast_setsockopt_option(IPPROTO_IP, option),
                "fast setsockopt whitelist must defer legacy option {option}"
            );
        }

        // Explicit FD teardown outside the process lock and registry verification.
        let raw_desc = proc.lock().remove_fd(raw_fd);
        drop(raw_desc);
        assert!(crate::packet_sock::get_packet_socket(raw_sock_id).is_none());

        for (fd, sock_id) in fds {
            let desc = proc.lock().remove_fd(fd);
            drop(desc);
            assert!(net::socket_table().get(sock_id).is_none());
        }
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn legacy_iptables_getsockopt_dispatch_returns_enoprotoopt_directly() {
        use crate::process::{self, Process, ProcessNameSnapshot, PROCESS_TABLE};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let [pid] = process::reserve_test_pids();
        struct RestorePid(ProcessId, Option<ProcessId>);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                let removed = PROCESS_TABLE.lock()[self.0].take();
                drop(removed);
            }
        }
        let _restore = RestorePid(pid, current_pid());
        let name = ProcessNameSnapshot::from_parts("ipt-getsockopt", "");
        let proc = Process::try_new_pcb(pid, 0, name, 120).expect("test process");
        PROCESS_TABLE.lock()[pid] = Some(proc.clone());
        process::set_current_pid(Some(pid));

        // Grant CAP_NET_RAW + CAP_NET_ADMIN so we can also open a raw IPv4 socket.
        proc.lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.cap_effective = (1u64 << process::CAP_NET_ADMIN) | (1u64 << process::CAP_NET_RAW);
                c.cap_permitted = c.cap_effective;
            });

        // Shared signed-length validator rejects negative optlen with EINVAL.
        assert_eq!(
            validate_getsockopt_optlen(u32::MAX),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(
            validate_getsockopt_optlen(i32::MIN as u32),
            Err(SyscallError::EINVAL)
        );
        assert_eq!(validate_getsockopt_optlen(0), Ok(0));
        assert_eq!(validate_getsockopt_optlen(84), Ok(84));

        // Invalid descriptor fails with EBADF at syscall entry.
        assert_eq!(
            sys_getsockopt(
                999,
                IPPROTO_IP,
                IPT_SO_GET_INFO,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                Some(&proc),
            ),
            Err(SyscallError::EBADF)
        );

        let v4_udp_fd = sys_socket(AF_INET as i32, net::SocketType::SOCK_DGRAM as i32, 0)
            .expect("v4 udp") as i32;
        let v4_tcp_fd = sys_socket(AF_INET as i32, net::SocketType::SOCK_STREAM as i32, 0)
            .expect("v4 tcp") as i32;
        let v6_udp_fd = sys_socket(AF_INET6 as i32, net::SocketType::SOCK_DGRAM as i32, 0)
            .expect("v6 udp") as i32;
        let v6_tcp_fd = sys_socket(AF_INET6 as i32, net::SocketType::SOCK_STREAM as i32, 0)
            .expect("v6 tcp") as i32;
        let raw_fd = sys_socket(
            AF_INET as i32,
            3, /* SOCK_RAW */
            net::packet_sock::IPPROTO_RAW as i32,
        )
        .expect("v4 raw") as i32;

        // Syscall wrappers reject null optlen with EFAULT for INET (v4/v6 UDP/TCP) and raw IPv4 sockets.
        for fd in [v4_udp_fd, v4_tcp_fd, v6_udp_fd, v6_tcp_fd, raw_fd] {
            for option in [
                IPT_SO_GET_INFO,
                IPT_SO_GET_ENTRIES,
                IPT_SO_GET_REVISION_MATCH,
                IPT_SO_GET_REVISION_TARGET,
            ] {
                assert_eq!(
                    sys_getsockopt(
                        fd,
                        IPPROTO_IP,
                        option,
                        core::ptr::null_mut(),
                        core::ptr::null_mut(),
                        Some(&proc),
                    ),
                    Err(SyscallError::EFAULT),
                    "null optlen on fd {fd} option {option}"
                );
            }
        }

        // Exercise real production `dispatch_inet_getsockopt` on IPv4/IPv6 UDP and TCP sockets.
        let v4_udp = match resolve_socket_meta_fd(v4_udp_fd, Some(&proc), false).expect("v4 udp") {
            ResolvedSocketMeta::Inet { socket, .. } => socket,
            ResolvedSocketMeta::Unix { .. } => unreachable!(),
        };
        let v4_tcp = match resolve_socket_meta_fd(v4_tcp_fd, Some(&proc), false).expect("v4 tcp") {
            ResolvedSocketMeta::Inet { socket, .. } => socket,
            ResolvedSocketMeta::Unix { .. } => unreachable!(),
        };
        let v6_udp = match resolve_socket_meta_fd(v6_udp_fd, Some(&proc), false).expect("v6 udp") {
            ResolvedSocketMeta::Inet { socket, .. } => socket,
            ResolvedSocketMeta::Unix { .. } => unreachable!(),
        };
        let v6_tcp = match resolve_socket_meta_fd(v6_tcp_fd, Some(&proc), false).expect("v6 tcp") {
            ResolvedSocketMeta::Inet { socket, .. } => socket,
            ResolvedSocketMeta::Unix { .. } => unreachable!(),
        };

        for (label, sock) in [
            ("v4-udp", &v4_udp),
            ("v4-tcp", &v4_tcp),
            ("v6-udp", &v6_udp),
            ("v6-tcp", &v6_tcp),
        ] {
            for option in [
                IPT_SO_GET_INFO,
                IPT_SO_GET_ENTRIES,
                IPT_SO_GET_REVISION_MATCH,
                IPT_SO_GET_REVISION_TARGET,
            ] {
                for len in [0u32, 30, 84, 96] {
                    assert_eq!(
                        dispatch_inet_getsockopt(sock, IPPROTO_IP, option, len, |_| {
                            panic!("{label}: unsupported option {option} must not touch optval");
                        }),
                        Err(SyscallError::ENOPROTOOPT),
                        "{label}: getsockopt {option} len {len}"
                    );
                }
            }
        }

        // Positive controls on INET getter dispatch:
        // 1. SO_ORIGINAL_DST remains active (ENOENT on unconnected IPv4 TCP socket, ENOPROTOOPT on IPv6).
        assert_eq!(
            dispatch_inet_getsockopt(
                &v4_tcp,
                IPPROTO_IP,
                SO_ORIGINAL_DST,
                core::mem::size_of::<SockAddrIn>() as u32,
                |_| panic!("unconnected SO_ORIGINAL_DST must not write"),
            ),
            Err(SyscallError::ENOENT)
        );
        for (label, sock) in [("v6-udp", &v6_udp), ("v6-tcp", &v6_tcp)] {
            assert_eq!(
                dispatch_inet_getsockopt(
                    sock,
                    IPPROTO_IP,
                    SO_ORIGINAL_DST,
                    core::mem::size_of::<SockAddrIn>() as u32,
                    |_| panic!("{label} SO_ORIGINAL_DST must not write"),
                ),
                Err(SyscallError::ENOPROTOOPT)
            );
            // 2. IPPROTO_IPV6 options 66 (IPV6_RECVTCLASS) and 67 (IPV6_TCLASS) share numeric values
            //    with IPT_SO_GET_REVISION_MATCH/TARGET and must keep working on IPv6 sockets.
            for option in [IPV6_RECVTCLASS, IPV6_TCLASS] {
                let mut wrote = alloc::vec::Vec::new();
                assert_eq!(
                    dispatch_inet_getsockopt(sock, IPPROTO_IPV6, option, 4, |data| {
                        wrote.extend_from_slice(data);
                        Ok(0)
                    }),
                    Ok(0),
                    "{label}: IPPROTO_IPV6 option {option} must remain supported"
                );
                assert_eq!(wrote.len(), 4);
            }
        }

        // Exercise real production `dispatch_packet_getsockopt` on raw IPv4 (`AF_INET, SOCK_RAW, IPPROTO_RAW`).
        let (raw_cap_id, raw_sock_id, _) = try_packet_handle_from_fd(raw_fd)
            .expect("raw handle")
            .expect("raw fd");
        let (_entry, raw_sock) = resolve_packet_socket(raw_cap_id, raw_sock_id).expect("raw sock");
        for option in [
            IPT_SO_GET_INFO,
            IPT_SO_GET_ENTRIES,
            IPT_SO_GET_REVISION_MATCH,
            IPT_SO_GET_REVISION_TARGET,
        ] {
            for optval_is_null in [true, false] {
                for len in [0usize, 30, 84, 96] {
                    assert_eq!(
                        dispatch_packet_getsockopt(
                            &raw_sock,
                            IPPROTO_IP,
                            option,
                            len,
                            optval_is_null,
                            |_| {
                                panic!(
                                    "raw IPv4: unsupported option {option} must not touch optval"
                                );
                            },
                        ),
                        Err(SyscallError::ENOPROTOOPT),
                        "raw IPv4 getsockopt {option} len {len} null={optval_is_null}"
                    );
                }
            }
        }
        // Positive controls on raw IPv4 getter dispatch: IP_HDRINCL (defaults true for IPPROTO_RAW)
        // preserves null-optval EFAULT precedence ahead of short-buffer EINVAL and writes exact bytes.
        assert_eq!(
            dispatch_packet_getsockopt(
                &raw_sock,
                IPPROTO_IP,
                net::packet_sock::IP_HDRINCL,
                2,
                true,
                |_| panic!("null optval IP_HDRINCL must not write"),
            ),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(
            dispatch_packet_getsockopt(
                &raw_sock,
                IPPROTO_IP,
                net::packet_sock::IP_HDRINCL,
                2,
                false,
                |_| panic!("short IP_HDRINCL buffer must not write"),
            ),
            Err(SyscallError::EINVAL)
        );
        let mut hdrincl_bytes = alloc::vec::Vec::new();
        assert_eq!(
            dispatch_packet_getsockopt(
                &raw_sock,
                IPPROTO_IP,
                net::packet_sock::IP_HDRINCL,
                4,
                false,
                |d| {
                    hdrincl_bytes.extend_from_slice(d);
                    Ok(0)
                },
            ),
            Ok(0)
        );
        assert_eq!(hdrincl_bytes, 1i32.to_ne_bytes());

        // Fast-path getsockopt whitelist must unconditionally exclude legacy IP options while
        // still matching genuine fast-path options.
        assert!(is_fast_getsockopt_option(SOL_SOCKET, SO_REUSEADDR));
        assert!(is_fast_getsockopt_option(IPPROTO_TCP, TCP_NODELAY));
        for option in [
            IPT_SO_GET_INFO,
            IPT_SO_GET_ENTRIES,
            IPT_SO_GET_REVISION_MATCH,
            IPT_SO_GET_REVISION_TARGET,
        ] {
            assert!(
                !is_fast_getsockopt_option(IPPROTO_IP, option),
                "fast getsockopt whitelist must defer legacy option {option}"
            );
        }

        // Explicit teardown and socket-registry verification.
        let v4_udp_id = v4_udp.id;
        let v4_tcp_id = v4_tcp.id;
        let v6_udp_id = v6_udp.id;
        let v6_tcp_id = v6_tcp.id;
        drop(v4_udp);
        drop(v4_tcp);
        drop(v6_udp);
        drop(v6_tcp);
        drop(raw_sock);
        for fd in [v4_udp_fd, v4_tcp_fd, v6_udp_fd, v6_tcp_fd, raw_fd] {
            let desc = proc.lock().remove_fd(fd);
            drop(desc);
        }
        assert!(net::socket_table().get(v4_udp_id).is_none());
        assert!(net::socket_table().get(v4_tcp_id).is_none());
        assert!(net::socket_table().get(v6_udp_id).is_none());
        assert!(net::socket_table().get(v6_tcp_id).is_none());
        assert!(crate::packet_sock::get_packet_socket(raw_sock_id).is_none());
    }

    #[test]
    fn zerocopy_errqueue_cmsg_matches_linux_x86_64_abi() {
        let notif = net::ZeroCopyNotification {
            lo: 4,
            hi: 9,
            copied: true,
        };
        let v4 = encode_zerocopy_errqueue_cmsg(net::SocketDomain::Inet4, notif);
        assert_eq!(v4.len(), 32);
        assert_eq!(usize::from_ne_bytes(v4[0..8].try_into().unwrap()), 32);
        assert_eq!(
            i32::from_ne_bytes(v4[8..12].try_into().unwrap()),
            IPPROTO_IP
        );
        assert_eq!(
            i32::from_ne_bytes(v4[12..16].try_into().unwrap()),
            IP_RECVERR
        );
        assert_eq!(u32::from_ne_bytes(v4[16..20].try_into().unwrap()), 0);
        assert_eq!(v4[20], SO_EE_ORIGIN_ZEROCOPY);
        assert_eq!(v4[21], 0);
        assert_eq!(v4[22], SO_EE_CODE_ZEROCOPY_COPIED);
        assert_eq!(v4[23], 0);
        assert_eq!(u32::from_ne_bytes(v4[24..28].try_into().unwrap()), 4);
        assert_eq!(u32::from_ne_bytes(v4[28..32].try_into().unwrap()), 9);

        let v6 = encode_zerocopy_errqueue_cmsg(
            net::SocketDomain::Inet6,
            net::ZeroCopyNotification {
                lo: 12,
                hi: 12,
                copied: false,
            },
        );
        assert_eq!(
            i32::from_ne_bytes(v6[8..12].try_into().unwrap()),
            IPPROTO_IPV6
        );
        assert_eq!(
            i32::from_ne_bytes(v6[12..16].try_into().unwrap()),
            IPV6_RECVERR
        );
        assert_eq!(v6[22], 0);
        assert_eq!(u32::from_ne_bytes(v6[24..28].try_into().unwrap()), 12);
        assert_eq!(u32::from_ne_bytes(v6[28..32].try_into().unwrap()), 12);
    }

    fn append_test_cmsg(buf: &mut alloc::vec::Vec<u8>, level: i32, ty: i32, payload: &[u8]) {
        let cmsg_len = INET_CMSG_HDR_LEN + payload.len();
        let space = inet_cmsg_align(cmsg_len).unwrap();
        let start = buf.len();
        buf.resize(start + space, 0);
        buf[start..start + 8].copy_from_slice(&cmsg_len.to_ne_bytes());
        buf[start + 8..start + 12].copy_from_slice(&level.to_ne_bytes());
        buf[start + 12..start + 16].copy_from_slice(&ty.to_ne_bytes());
        buf[start + 16..start + 16 + payload.len()].copy_from_slice(payload);
    }

    #[test]
    fn inet_send_cmsg_parses_v4_v6_and_udp_segment_overrides() {
        let mut v4_buf = alloc::vec::Vec::new();
        let mut pktinfo = [0u8; 12];
        pktinfo[0..4].copy_from_slice(&(net::IFINDEX_LO as i32).to_ne_bytes());
        pktinfo[4..8].copy_from_slice(&[127, 0, 0, 1]);
        append_test_cmsg(&mut v4_buf, IPPROTO_IP, IP_PKTINFO, &pktinfo);
        append_test_cmsg(&mut v4_buf, IPPROTO_IP, IP_TTL, &33i32.to_ne_bytes());
        append_test_cmsg(&mut v4_buf, IPPROTO_IP, IP_TOS, &[0x2cu8]);
        append_test_cmsg(&mut v4_buf, SOL_UDP, UDP_SEGMENT, &1200u16.to_ne_bytes());

        let parsed = parse_inet_send_cmsgs_slice(
            net::SocketDomain::Inet4,
            cap::NamespaceId(0),
            true,
            &v4_buf,
        )
        .expect("valid v4 cmsg chain");
        assert_eq!(parsed.ip_src_override, Some(net::Ipv4Addr::LOCALHOST));
        assert_eq!(parsed.ip_ifindex_override, Some(net::IFINDEX_LO));
        assert_eq!(parsed.ip_ttl_override, Some(33));
        assert_eq!(parsed.ip_tos_override, Some(0x2c));
        assert_eq!(parsed.udp_gso_override, Some(1200));
        assert!(parsed.has_ip_cmsg);
        assert!(parsed.has_udp_cmsg);
        assert!(!parsed.has_ipv6_native_cmsg);

        // Also accept 4-byte IP_TOS integer form.
        let mut tos4_buf = alloc::vec::Vec::new();
        append_test_cmsg(&mut tos4_buf, IPPROTO_IP, IP_TOS, &0xb8i32.to_ne_bytes());
        let parsed_tos4 = parse_inet_send_cmsgs_slice(
            net::SocketDomain::Inet4,
            cap::NamespaceId(0),
            true,
            &tos4_buf,
        )
        .expect("4-byte IP_TOS");
        assert_eq!(parsed_tos4.ip_tos_override, Some(0xb8));

        // IPv6 cmsg chain: IPV6_PKTINFO + IPV6_HOPLIMIT + IPV6_TCLASS.
        let mut v6_buf = alloc::vec::Vec::new();
        let mut pktinfo6 = [0u8; 20];
        pktinfo6[0..16].copy_from_slice(&net::Ipv6Addr::LOOPBACK.0);
        pktinfo6[16..20].copy_from_slice(&net::IFINDEX_LO.to_ne_bytes());
        append_test_cmsg(&mut v6_buf, IPPROTO_IPV6, IPV6_PKTINFO, &pktinfo6);
        append_test_cmsg(
            &mut v6_buf,
            IPPROTO_IPV6,
            IPV6_HOPLIMIT,
            &17i32.to_ne_bytes(),
        );
        append_test_cmsg(
            &mut v6_buf,
            IPPROTO_IPV6,
            IPV6_TCLASS,
            &0x48i32.to_ne_bytes(),
        );
        let parsed6 = parse_inet_send_cmsgs_slice(
            net::SocketDomain::Inet6,
            cap::NamespaceId(0),
            true,
            &v6_buf,
        )
        .expect("valid v6 cmsg chain");
        assert_eq!(parsed6.ipv6_src_override, Some(net::Ipv6Addr::LOOPBACK));
        assert_eq!(parsed6.ipv6_ifindex_override, Some(net::IFINDEX_LO));
        assert_eq!(parsed6.ipv6_hoplimit_override, Some(17));
        assert_eq!(parsed6.ipv6_tclass_override, Some(0x48));
        assert!(parsed6.has_ipv6_native_cmsg);

        // Dual-stack IPv4-mapped IPV6_PKTINFO translates cleanly for v4-mapped replies.
        let mut mapped_buf = alloc::vec::Vec::new();
        let mut mapped_pktinfo = [0u8; 20];
        mapped_pktinfo[0..16]
            .copy_from_slice(&net::Ipv6Addr::from_ipv4_mapped(net::Ipv4Addr::LOCALHOST).0);
        mapped_pktinfo[16..20].copy_from_slice(&net::IFINDEX_LO.to_ne_bytes());
        append_test_cmsg(&mut mapped_buf, IPPROTO_IPV6, IPV6_PKTINFO, &mapped_pktinfo);
        let parsed_mapped = parse_inet_send_cmsgs_slice(
            net::SocketDomain::Inet6,
            cap::NamespaceId(0),
            true,
            &mapped_buf,
        )
        .expect("mapped IPV6_PKTINFO");
        assert!(parsed_mapped.has_ipv6_mapped_pktinfo);
        assert!(!parsed_mapped.has_ipv6_native_cmsg);
        let translated = parsed_mapped
            .translate_for_v4_mapped()
            .expect("translate mapped IPV6_PKTINFO");
        assert_eq!(translated.ip_src_override, Some(net::Ipv4Addr::LOCALHOST));
        assert_eq!(translated.ip_ifindex_override, Some(net::IFINDEX_LO));
    }

    #[test]
    fn inet_send_cmsg_rejects_malformed_and_invalid_entries() {
        // Trailing bytes shorter than cmsghdr -> EINVAL.
        assert_eq!(
            parse_inet_send_cmsgs_slice(
                net::SocketDomain::Inet4,
                cap::NamespaceId(0),
                true,
                &[0u8; 8],
            )
            .unwrap_err(),
            SyscallError::EINVAL
        );
        // Out-of-range IP_TTL (0 and 256) -> EINVAL.
        let mut bad_ttl = alloc::vec::Vec::new();
        append_test_cmsg(&mut bad_ttl, IPPROTO_IP, IP_TTL, &0i32.to_ne_bytes());
        assert_eq!(
            parse_inet_send_cmsgs_slice(
                net::SocketDomain::Inet4,
                cap::NamespaceId(0),
                true,
                &bad_ttl,
            )
            .unwrap_err(),
            SyscallError::EINVAL
        );
        // Datagram-only IP_TTL rejected on TCP sockets -> EINVAL.
        let mut good_ttl = alloc::vec::Vec::new();
        append_test_cmsg(&mut good_ttl, IPPROTO_IP, IP_TTL, &64i32.to_ne_bytes());
        assert_eq!(
            parse_inet_send_cmsgs_slice(
                net::SocketDomain::Inet4,
                cap::NamespaceId(0),
                false,
                &good_ttl,
            )
            .unwrap_err(),
            SyscallError::EINVAL
        );
        // IPv6 cmsg rejected on AF_INET socket -> EINVAL.
        let mut v6_hop = alloc::vec::Vec::new();
        append_test_cmsg(
            &mut v6_hop,
            IPPROTO_IPV6,
            IPV6_HOPLIMIT,
            &64i32.to_ne_bytes(),
        );
        assert_eq!(
            parse_inet_send_cmsgs_slice(
                net::SocketDomain::Inet4,
                cap::NamespaceId(0),
                true,
                &v6_hop,
            )
            .unwrap_err(),
            SyscallError::EINVAL
        );
        // Non-local IP_PKTINFO ipi_spec_dst -> EADDRNOTAVAIL.
        let mut bad_src = alloc::vec::Vec::new();
        let mut pktinfo = [0u8; 12];
        pktinfo[4..8].copy_from_slice(&[203, 0, 113, 9]);
        append_test_cmsg(&mut bad_src, IPPROTO_IP, IP_PKTINFO, &pktinfo);
        assert_eq!(
            parse_inet_send_cmsgs_slice(
                net::SocketDomain::Inet4,
                cap::NamespaceId(0),
                true,
                &bad_src,
            )
            .unwrap_err(),
            SyscallError::EADDRNOTAVAIL
        );
    }

    #[test]
    fn inet_recv_cmsg_encodes_all_ancillary_headers_and_handles_ctrunc() {
        let mut out = [0u8; 256];
        let out_cap = out.len();
        let mut written = 0usize;
        let mut ctrunc = false;

        let mut pktinfo = [0u8; 12];
        pktinfo[0..4].copy_from_slice(&(net::IFINDEX_LO as i32).to_ne_bytes());
        pktinfo[4..8].copy_from_slice(&[127, 0, 0, 1]);
        pktinfo[8..12].copy_from_slice(&[127, 0, 0, 1]);
        put_inet_cmsg(
            &mut out,
            out_cap,
            &mut written,
            &mut ctrunc,
            IPPROTO_IP,
            IP_PKTINFO,
            &pktinfo,
        );
        put_inet_cmsg(
            &mut out,
            out_cap,
            &mut written,
            &mut ctrunc,
            IPPROTO_IP,
            IP_TTL,
            &55i32.to_ne_bytes(),
        );
        put_inet_cmsg(
            &mut out,
            out_cap,
            &mut written,
            &mut ctrunc,
            IPPROTO_IP,
            IP_TOS,
            &[0x28u8],
        );

        assert!(!ctrunc);
        // 32 (IP_PKTINFO) + 24 (IP_TTL) + 24 (IP_TOS) = 80 bytes.
        assert_eq!(written, 80);
        assert_eq!(usize::from_ne_bytes(out[0..8].try_into().unwrap()), 28);
        assert_eq!(
            i32::from_ne_bytes(out[8..12].try_into().unwrap()),
            IPPROTO_IP
        );
        assert_eq!(
            i32::from_ne_bytes(out[12..16].try_into().unwrap()),
            IP_PKTINFO
        );
        assert_eq!(usize::from_ne_bytes(out[32..40].try_into().unwrap()), 20);
        assert_eq!(i32::from_ne_bytes(out[48..52].try_into().unwrap()), 55);
        assert_eq!(usize::from_ne_bytes(out[56..64].try_into().unwrap()), 17);
        assert_eq!(out[72], 0x28);

        // Exact CMSG_LEN(12) == 28 fits without MSG_CTRUNC; 27 triggers MSG_CTRUNC.
        let mut exact_out = [0u8; 256];
        let mut exact_written = 0usize;
        let mut exact_ctrunc = false;
        put_inet_cmsg(
            &mut exact_out,
            28,
            &mut exact_written,
            &mut exact_ctrunc,
            IPPROTO_IP,
            IP_PKTINFO,
            &pktinfo,
        );
        assert!(!exact_ctrunc);
        assert_eq!(exact_written, 28);

        // Partial truncation (16 <= rem < 28): Linux put_cmsg clips cmsg_len and payload
        // to `rem`, sets MSG_CTRUNC, and consumes remaining space so later cmsgs cannot fit.
        let mut short_out = [0u8; 256];
        let mut short_written = 0usize;
        let mut short_ctrunc = false;
        put_inet_cmsg(
            &mut short_out,
            27,
            &mut short_written,
            &mut short_ctrunc,
            IPPROTO_IP,
            IP_PKTINFO,
            &pktinfo,
        );
        assert!(short_ctrunc);
        assert_eq!(short_written, 27);
        assert_eq!(
            usize::from_ne_bytes(short_out[0..8].try_into().unwrap()),
            27
        );
        assert_eq!(
            i32::from_ne_bytes(short_out[8..12].try_into().unwrap()),
            IPPROTO_IP
        );
        assert_eq!(
            i32::from_ne_bytes(short_out[12..16].try_into().unwrap()),
            IP_PKTINFO
        );
        assert_eq!(&short_out[16..27], &pktinfo[..11]);
        // Subsequent IP_TTL must NOT overwrite or append into the exhausted buffer.
        put_inet_cmsg(
            &mut short_out,
            27,
            &mut short_written,
            &mut short_ctrunc,
            IPPROTO_IP,
            IP_TTL,
            &55i32.to_ne_bytes(),
        );
        assert_eq!(short_written, 27);

        // Smaller than cmsghdr (< 16 bytes): MSG_CTRUNC and 0 bytes written.
        let mut tiny_out = [0u8; 256];
        let mut tiny_written = 0usize;
        let mut tiny_ctrunc = false;
        put_inet_cmsg(
            &mut tiny_out,
            15,
            &mut tiny_written,
            &mut tiny_ctrunc,
            IPPROTO_IP,
            IP_PKTINFO,
            &pktinfo,
        );
        assert!(tiny_ctrunc);
        assert_eq!(tiny_written, 0);
    }

    #[test]
    fn so_timestamp_and_timestampns_toggle_mutually_exclusive() {
        mm::publish_heap_budgets();
        let table = net::SocketTable::new();
        let label = net::SocketLabel {
            creator: lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0),
            secmark: 0,
        };
        let sock = table
            .create_udp_socket(label, cap::NamespaceId(0))
            .expect("create udp socket");
        assert!(!sock.so_timestamp());
        assert!(!sock.so_timestampns());

        sock.set_so_timestamp(true);
        assert!(sock.so_timestamp());
        assert!(!sock.so_timestampns());

        sock.set_so_timestampns(true);
        assert!(!sock.so_timestamp());
        assert!(sock.so_timestampns());
        // Disabling SO_TIMESTAMP clears SO_TIMESTAMPNS as well (Linux net/core/sock.c).
        sock.set_so_timestamp(false);
        assert!(!sock.so_timestamp());
        assert!(!sock.so_timestampns());
        assert_eq!(sock.timestamp_mode(), 0);

        sock.set_so_timestamp(true);
        assert!(sock.so_timestamp());
        assert!(!sock.so_timestampns());
        // Disabling SO_TIMESTAMPNS clears SO_TIMESTAMP as well.
        sock.set_so_timestampns(false);
        assert!(!sock.so_timestamp());
        assert!(!sock.so_timestampns());
        assert_eq!(sock.timestamp_mode(), 0);

        table.close(sock.id);
    }

    #[test]
    fn dual_stack_ipv4_packet_gates_v6_hoplimit_and_tclass_cmsgs() {
        mm::publish_heap_budgets();
        let table = net::SocketTable::new();
        let label = net::SocketLabel {
            creator: lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0),
            secmark: 0,
        };
        let sock = table
            .create_udp_socket_in_domain(net::SocketDomain::Inet6, label, cap::NamespaceId(705))
            .expect("create dual-stack v6 udp");
        sock.set_ipv6_recvhoplimit(true);
        sock.set_ipv6_recvtclass(true);
        sock.set_ipv6_recvpktinfo(false);

        let ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let port = table
            .bind_udp(
                &sock,
                &ctx,
                cap::CapId::INVALID,
                net::Ipv4Addr::LOCALHOST,
                Some(29_707),
                true,
                net::BindCharge::None,
            )
            .expect("bind dual-stack");
        assert!(table.deliver_udp_for_dst_with_meta(
            cap::NamespaceId(705),
            net::Ipv4Addr::LOCALHOST,
            port,
            net::Ipv4Addr::LOCALHOST,
            29_708,
            b"v4-on-v6",
            1,
            net::UdpRxMeta::new(net::Ipv4Addr::LOCALHOST, net::IFINDEX_LO, 44, 0x10),
        ));
        let mut saw_ctrl = None;
        let _ = table.recv_from_udp_with_commit_peek(
            &sock,
            &ctx,
            cap::CapId::INVALID,
            Some(0),
            false,
            |pkt| {
                // Even with no control buffer, IPv4 datagram must not emit IPV6_HOPLIMIT/IPV6_TCLASS
                // or spuriously flag MSG_CTRUNC.
                saw_ctrl = Some(write_inet_recv_cmsgs(&sock, Some(pkt), None, None)?);
                Ok::<usize, SyscallError>(pkt.payload().len())
            },
        );
        assert_eq!(saw_ctrl, Some((0, false)));

        table.close(sock.id);
    }

    #[test]
    fn blocking_tcp_connect_sleeps_on_wait_queue_and_handles_wake_rst_timeout_eintr() {
        let _cpu_ctx_guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let table = net::SocketTable::new();
        let ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let label = net::SocketLabel {
            creator: ctx.clone(),
            secmark: 0,
        };
        let make_syn_sent = |port: u16| {
            let sock = table
                .create_tcp_socket(label.clone(), cap::NamespaceId(706))
                .expect("create tcp socket");
            let (_syn, tfo) = table
                .connect_with_fastopen_opts(
                    &sock,
                    &ctx,
                    cap::CapId::INVALID,
                    net::Ipv4Addr([10, 0, 2, 15]),
                    net::Ipv4Addr([10, 0, 2, 2]),
                    port,
                    &[],
                    false,
                )
                .expect("initiate SynSent");
            assert_eq!(tfo, 0);
            sock.set_tcp_state_for_hosted_test(net::TcpState::SynSent);
            assert_eq!(sock.tcp_state(), Some(net::TcpState::SynSent));
            assert!(sock.tcp_waiters().is_some());
            sock
        };

        // 0. SYN-ACK transitioning `SynSent -> Established` wakes `tcp_waiters`
        //    and completes blocking connect after a single sleep.
        {
            let sock = make_syn_sent(4490);
            let mut sleeps = 0usize;
            let res =
                wait_tcp_connect_complete(&table, &sock, 0, 5_000_000_000, |w, epoch, rem| {
                    sleeps += 1;
                    assert_eq!(w.wake_epoch(), epoch);
                    assert!(rem > 0 && rem <= 5_000_000_000);
                    sock.set_tcp_state_for_hosted_test(net::TcpState::Established);
                    sock.wake_tcp_waiters();
                    assert!(w.wake_epoch() > epoch);
                    net::WaitOutcome::Woken
                });
            assert_eq!(res, Ok(0));
            assert_eq!(sleeps, 1);
            table.close(sock.id);
        }

        // 1. Timeout sleeps once on `tcp_waiters`, aborts the TCB, and returns ETIMEDOUT.
        {
            let sock = make_syn_sent(4491);
            let mut sleeps = 0usize;
            let res =
                wait_tcp_connect_complete(&table, &sock, 0, 5_000_000_000, |w, epoch, rem| {
                    sleeps += 1;
                    assert_eq!(w.wake_epoch(), epoch);
                    assert!(rem > 0 && rem <= 5_000_000_000);
                    net::WaitOutcome::TimedOut
                });
            assert_eq!(res, Err(SyscallError::ETIMEDOUT));
            assert_eq!(sleeps, 1);
            assert_eq!(sock.tcp_state(), None);
            table.close(sock.id);
        }

        // 2. Signal interruption aborts an in-flight SynSent TCB and returns EINTR,
        //    but preserves an already-Established connection (including TFO data).
        {
            let sock = make_syn_sent(4492);
            let mut sleeps = 0usize;
            let res =
                wait_tcp_connect_complete(&table, &sock, 0, 5_000_000_000, |_w, _ep, _rem| {
                    sleeps += 1;
                    net::WaitOutcome::Interrupted
                });
            assert_eq!(res, Err(SyscallError::EINTR));
            assert_eq!(sleeps, 1);
            assert_eq!(sock.tcp_state(), None);
            table.close(sock.id);

            let sock_est = make_syn_sent(4495);
            let res_est =
                wait_tcp_connect_complete(&table, &sock_est, 16, 5_000_000_000, |_w, _ep, _rem| {
                    sock_est.set_tcp_state_for_hosted_test(net::TcpState::Established);
                    net::WaitOutcome::Interrupted
                });
            assert_eq!(res_est, Ok(16));
            assert_eq!(sock_est.tcp_state(), Some(net::TcpState::Established));
            table.close(sock_est.id);
        }

        // 3. Abort / RST closes and wakes `state_waiters`, advancing its epoch so
        //    no wakeup is lost before sleeping, and connect returns ECONNREFUSED;
        //    post-establishment CloseWait succeeds and post-establishment RST
        //    preserves ECONNRESET.
        {
            let sock = make_syn_sent(4493);
            let mut sleeps = 0usize;
            let res =
                wait_tcp_connect_complete(&table, &sock, 0, 5_000_000_000, |w, epoch, _rem| {
                    sleeps += 1;
                    table.abort_tcp_connect(&sock);
                    assert!(
                        w.wake_epoch() > epoch,
                        "abort_tcp_connect must advance state_waiters wake_epoch"
                    );
                    assert!(
                        w.is_closed(),
                        "abort_tcp_connect must close state_waiters to wake sleepers"
                    );
                    net::WaitOutcome::Closed
                });
            assert_eq!(res, Err(SyscallError::ECONNREFUSED));
            assert_eq!(sleeps, 1);
            assert_eq!(sock.tcp_state(), None);
            table.close(sock.id);

            // Peer FIN right after SYN-ACK (`CloseWait`) must succeed immediately.
            let sock_cw = make_syn_sent(4496);
            let res_cw =
                wait_tcp_connect_complete(&table, &sock_cw, 0, 5_000_000_000, |_w, _ep, _rem| {
                    sock_cw.set_tcp_state_for_hosted_test(net::TcpState::CloseWait);
                    net::WaitOutcome::Woken
                });
            assert_eq!(res_cw, Ok(0));
            assert_eq!(sock_cw.tcp_state(), Some(net::TcpState::CloseWait));
            table.close(sock_cw.id);

            // Post-establishment RST (`ECONNRESET` = 104) must return ECONNRESET,
            // never ECONNREFUSED.
            let sock_rst = make_syn_sent(4497);
            let res_rst =
                wait_tcp_connect_complete(&table, &sock_rst, 0, 5_000_000_000, |_w, _ep, _rem| {
                    sock_rst.set_pending_error(104);
                    table.abort_tcp_connect(&sock_rst);
                    net::WaitOutcome::Closed
                });
            assert_eq!(res_rst, Err(SyscallError::ECONNRESET));
            table.close(sock_rst.id);

            // Concurrent reconnect after RST cleanup must NOT be aborted or
            // mistaken for our attempt completing.
            let sock_rep = make_syn_sent(4498);
            let res_rep =
                wait_tcp_connect_complete(&table, &sock_rep, 0, 5_000_000_000, |_w, _ep, _rem| {
                    table.abort_tcp_connect(&sock_rep);
                    let _ = table
                        .connect_with_fastopen_opts(
                            &sock_rep,
                            &ctx,
                            cap::CapId::INVALID,
                            net::Ipv4Addr([10, 0, 2, 15]),
                            net::Ipv4Addr([10, 0, 2, 2]),
                            4499,
                            &[],
                            false,
                        )
                        .expect("replacement connect");
                    sock_rep.set_tcp_state_for_hosted_test(net::TcpState::SynSent);
                    net::WaitOutcome::Closed
                });
            assert_eq!(res_rep, Err(SyscallError::ECONNREFUSED));
            assert_eq!(
                sock_rep.tcp_state(),
                Some(net::TcpState::SynSent),
                "stale waiter must never abort a replacement connect attempt"
            );
            table.abort_tcp_connect(&sock_rep);
            table.close(sock_rep.id);
        }

        // 4. `wake_tcp_waiters()` advances `wake_epoch` so `wait_since(old_epoch, ...)`
        //    returns `Woken` immediately without parking (lost-wakeup protection).
        {
            let sock = make_syn_sent(4494);
            let waiters = sock.tcp_waiters().expect("tcp_waiters");
            let epoch_before = waiters.wake_epoch();
            sock.wake_tcp_waiters();
            assert!(waiters.wake_epoch() > epoch_before);
            assert_eq!(
                waiters.wait_since(epoch_before, Some(1_000_000_000)),
                net::WaitOutcome::Woken
            );
            table.abort_tcp_connect(&sock);
            table.close(sock.id);
        }
    }

    #[test]
    fn killable_wait_mode_ignores_catchable_signals_and_aborts_on_sigkill() {
        mm::publish_heap_budgets();
        let wq = net::WaitQueue::new(mm::HeapClass::CoreProcess);
        let epoch0 = wq.wake_epoch();
        wq.wake_all();
        assert_eq!(
            wait_queue_killable_since(&wq, epoch0, None),
            net::WaitOutcome::Woken
        );
        wq.close();
        assert_eq!(
            wait_queue_killable_since(&wq, wq.wake_epoch(), None),
            net::WaitOutcome::Closed
        );

        let proc_arc = crate::process::Process::try_new_pcb(
            53_101,
            1,
            crate::process::ProcessNameSnapshot::from_parts("killable-test", ""),
            120,
        )
        .expect("fixture pcb");
        {
            let mut proc = proc_arc.lock();
            assert!(!killable_abort_locked(&proc));
            // Catchable / default-terminate signals (SIGUSR1, SIGTERM) must NOT abort TASK_KILLABLE.
            proc.pending_signals.set(crate::signal::Signal::SIGUSR1);
            proc.pending_signals.set(crate::signal::Signal::SIGTERM);
            assert!(!killable_abort_locked(&proc));
            // SIGKILL must abort TASK_KILLABLE immediately.
            proc.pending_signals.set(crate::signal::Signal::SIGKILL);
            assert!(killable_abort_locked(&proc));
            proc.pending_signals.clear_all();
            assert!(!killable_abort_locked(&proc));
            // pending_kill must also abort TASK_KILLABLE immediately.
            proc.pending_kill
                .store(true, core::sync::atomic::Ordering::Release);
            assert!(killable_abort_locked(&proc));
        }
    }

    #[test]
    fn paced_drain_notifies_registered_inet_socket_wait_key() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let _hooks_guard = net::install_socket_wait_hooks_for_test(&KERNEL_SOCKET_WAIT_HOOKS);

        let ns_id = 88_401u64;
        let ns = cap::NamespaceId(ns_id);
        let local_ip = net::Ipv4Addr::new(10, 244, 0, 2);
        let remote_ip = net::Ipv4Addr::new(198, 51, 100, 88);
        let local_port = 48_200u16;
        let remote_port = 443u16;
        let ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let table = net::socket_table();

        struct ScopedSock(net::SocketArc);
        impl Drop for ScopedSock {
            fn drop(&mut self) {
                net::socket_table().close(self.0.id);
            }
        }
        let sock = ScopedSock(
            table
                .create_tcp_socket_in_domain(
                    net::SocketDomain::Inet4,
                    net::SocketLabel {
                        creator: ctx,
                        secmark: 0,
                    },
                    ns,
                )
                .expect("create inet tcp socket"),
        );
        let mut tcb = net::tcp::TcpControlBlock::new_server(
            local_ip,
            local_port,
            remote_ip,
            remote_port,
            1000,
            2000,
        );
        tcb.state = net::tcp::TcpState::Established;
        tcb.snd_mss = net::tcp::TCP_ETHERNET_MSS;
        tcb.cwnd = 256 * 1024;
        tcb.snd_wnd = 256 * 1024;
        tcb.srtt_us = 200_000;
        sock.0
            .setup_active_tcp_for_test(local_ip, local_port, remote_ip, remote_port, tcb)
            .expect("attach tcp");
        let conn_gen = sock.0.active_tcp_conn_gen();
        let waiters = sock.0.tcp_waiters().expect("tcp_waiters");
        let wq_epoch_before = waiters.wake_epoch();
        let wait_key = crate::wait_key::WaitKey::InetSocket(sock.0.id);
        let guard = crate::wait_key::PollWaitGuard::try_acquire(&[wait_key])
            .expect("acquire InetSocket poll waiter");
        guard.prepare_scan();
        let epoch_before = crate::wait_key::current_epoch(wait_key);

        let flow_hash =
            net::qdisc::fq_flow_hash_v4(ns_id, local_ip, remote_ip, local_port, remote_port);
        for _ in 0..net::qdisc::FQ_DEFAULT_FLOW_PLIMIT {
            let item = net::qdisc::FqTxTcpSegment {
                sock_id: Some(sock.0.id),
                conn_gen,
                src_ip: Some(local_ip),
                dst_ip: remote_ip,
                net_ns_id: ns_id,
                ttl: 64,
                mss: 0,
                tx_device_pin: None,
                segment: net::WirePacket::try_copy_from_slice_for_test(&[0u8; 20]).expect("seg"),
            };
            net::qdisc::fq_enqueue_tcp_v4(flow_hash, item, 1_000_000, 1_000_000_000)
                .map_err(|(e, _)| e)
                .expect("fill fq");
        }
        assert!(!sock.0.poll_readiness().writable);
        // Drain paced TX queue -> must invoke SocketWaitHooks::wake_all -> notify_wait_key(InetSocket(id))!
        let drained = net::stack::drain_paced_tx_queue(2_000_000_000, 64);
        assert!(drained >= 1);
        assert!(
            crate::wait_key::current_epoch(wait_key) > epoch_before,
            "paced drain must advance WaitKey::InetSocket(id) epoch via kernel SocketWaitHooks"
        );
        assert!(
            guard.try_consume_wakeup_for_test(),
            "registered PollWaitGuard on WaitKey::InetSocket(id) must receive wakeup token"
        );
        assert_eq!(
            waiters.wait_since(wq_epoch_before, Some(1_000_000)),
            net::WaitOutcome::Woken,
            "tcp_waiters epoch must advance so blocking sendmsg wakes without lost wakeup"
        );
        assert!(sock.0.poll_readiness().writable);
        drop(guard);
    }

    /// Regression test for PR #502: `KernelSocketWaitHooks` must reject a
    /// `Zombie` or `Terminated` PCB with `WaitOutcome::NoProcess` across all
    /// wait modes without transitioning the PCB back to `Blocked`.
    #[test]
    fn socket_wait_hook_rejects_zombie_and_terminated_without_blocking() {
        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [pid] = crate::process::reserve_test_pids::<1>();
        let saved_pid = crate::process::current_pid();
        let pcb = crate::process::Process::try_new_pcb(
            pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("sock-zomb", ""),
            120,
        )
        .expect("sock-zomb pcb");
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let prev = table[pid].replace(Arc::clone(&pcb));
            drop(prev);
        }
        struct Cleanup {
            pid: crate::process::ProcessId,
            pcb: crate::process::ProcessArc,
            saved_pid: Option<crate::process::ProcessId>,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::set_current_pid(self.saved_pid);
                crate::process::remove_process_for_test(self.pid, &self.pcb);
            }
        }
        let _cleanup = Cleanup {
            pid,
            pcb: Arc::clone(&pcb),
            saved_pid,
        };
        crate::process::set_current_pid(Some(pid));

        let wq = net::WaitQueue::new(mm::HeapClass::SocketObject);
        let hooks = KernelSocketWaitHooks;

        for terminal_state in [
            crate::process::ProcessState::Zombie,
            crate::process::ProcessState::Terminated,
        ] {
            for mode in [
                SocketWaitMode::Interruptible,
                SocketWaitMode::Killable,
                SocketWaitMode::Uninterruptible,
            ] {
                pcb.lock().state = terminal_state;
                assert_eq!(
                    hooks.wait_impl(&wq, None, None, mode),
                    net::WaitOutcome::NoProcess,
                    "wait_impl must return NoProcess for {:?} in mode {:?}",
                    terminal_state,
                    mode
                );
                let p = pcb.lock();
                assert_eq!(
                    p.state, terminal_state,
                    "wait_impl must never flip {:?} back to Blocked",
                    terminal_state
                );
                assert_eq!(
                    p.active_socket_wait_gen
                        .load(core::sync::atomic::Ordering::Acquire),
                    0
                );
            }
        }
    }

    #[test]
    fn audit_449_tcp_accept_multi_waiter_epoch_never_loses_wakeup() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let table = net::socket_table();
        let ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let ns = cap::NamespaceId(44_905);

        struct ScopedSock(net::SocketArc);
        impl Drop for ScopedSock {
            fn drop(&mut self) {
                net::socket_table().close(self.0.id);
            }
        }

        let listener = ScopedSock(
            table
                .create_tcp_socket_in_domain(
                    net::SocketDomain::Inet4,
                    net::SocketLabel {
                        creator: ctx,
                        secmark: 0,
                    },
                    ns,
                )
                .expect("create tcp listener"),
        );
        table
            .listen(&listener.0, &ctx, cap::CapId::INVALID, 16, false)
            .expect("listen");

        let waiters = listener.0.listen_waiters().expect("listen_waiters");

        // Two concurrent acceptors T1 and T2 both snapshot `wake_epoch()` before
        // observing `NotReady` on the empty accept queue.
        let epoch_t1 = waiters.wake_epoch();
        let epoch_t2 = waiters.wake_epoch();
        assert!(!listener.0.poll_readiness().readable);

        // Two clients C1 and C2 arrive before either acceptor parks, advancing
        // `wake_epoch` by 2.
        waiters.wake_one();
        waiters.wake_one();
        assert_eq!(waiters.wake_epoch(), epoch_t1 + 2);

        // Under the epoch-safe `wait_since(epoch, None)` protocol used by TCP
        // `accept()` (#449 kc-socket-syscalls-5), BOTH T1 and T2 observe the
        // wakeups instead of T1 consuming a shared token and stranding T2.
        assert_eq!(
            waiters.wait_since(epoch_t1, None),
            net::WaitOutcome::Woken,
            "acceptor T1 must wake immediately on pre-captured epoch"
        );
        assert_eq!(
            waiters.wait_since(epoch_t2, None),
            net::WaitOutcome::Woken,
            "acceptor T2 must NOT be stranded after T1 wakes"
        );

        // Once both re-snapshot the updated epoch with no new connections, a
        // timed wait does not spin with a stale wakeup.
        let fresh_epoch = waiters.wake_epoch();
        assert_eq!(
            waiters.wait_since(fresh_epoch, Some(1)),
            net::WaitOutcome::TimedOut
        );

        // Closing the listener closes `listen_waiters`, causing blocked
        // acceptors to return `Closed` (-> ECONNABORTED).
        let before_close_epoch = waiters.wake_epoch();
        listener.0.mark_closed();
        assert_eq!(
            waiters.wait_since(before_close_epoch, None),
            net::WaitOutcome::Closed
        );
    }

    #[test]
    fn audit_449_sharded_socket_waiters_isolation_and_unexpired_zero_lookup() {
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        run_socket_waiter_deferred_free_self_test();

        // 1. `owner_uid` sits in existing struct padding (slot stays 56 bytes).
        assert_eq!(core::mem::size_of::<SocketWaiterSlot>(), 56);

        // 2. SplitMix64 shard hash spreads aligned WaitQueue addresses widely
        //    across the 64 independent shards.
        let mut seen_shards = 0u64;
        for i in 0..256usize {
            let addr = 0xFFFF_8880_0010_0000usize + i * 64;
            let idx = socket_waiter_shard_index(addr);
            assert!(idx < SOCKET_WAITER_SHARDS);
            seen_shards |= 1u64 << idx;
        }
        assert!(
            seen_shards.count_ones() >= 48,
            "expected broad shard distribution across 64 shards, got {} distinct",
            seen_shards.count_ones()
        );

        // 3. Per-UID fairness inside a single shard: non-root UID 1000 is capped
        //    at `SOCKET_WAITER_SHARD_NON_ROOT_CAP` (96/128), while UID 1001 and
        //    root UID 0 still succeed in the remaining 32 reserved slots.
        let mut shard = SocketWaiterShard::new_boxed();
        let q_flood = 0xFFFF_8880_1000_0040usize;
        for i in 0..SOCKET_WAITER_SHARD_NON_ROOT_CAP {
            assert!(shard.add_or_refresh_waiter_mono(
                q_flood,
                10_000 + i,
                1,
                1000,
                false,
                None,
                None,
            ));
        }
        assert!(
            !shard.add_or_refresh_waiter_mono(q_flood, 19_999, 1, 1000, false, None, None),
            "non-root UID past per-shard cap must be refused to protect other tenants"
        );
        // Refreshing an existing waiter of UID 1000 still succeeds at cap.
        assert!(shard.add_or_refresh_waiter_mono(q_flood, 10_000, 2, 1000, false, Some(500), None,));
        // Another non-root UID and root still get slots in the exact same shard.
        assert!(shard.add_or_refresh_waiter_mono(
            q_flood + 0x100,
            20_001,
            1,
            1001,
            false,
            Some(100),
            None,
        ));
        assert!(shard.add_or_refresh_waiter_mono(
            q_flood + 0x200,
            20_002,
            1,
            0,
            true,
            Some(200),
            Some(200_000_000),
        ));
        assert_eq!(shard.timed_count, 3);
        assert_eq!(shard.min_deadline_tick, 100);
        assert_eq!(shard.min_deadline_mono, 200_000_000);

        // 4. `check_timeouts_with_lookup` MUST make ZERO `try_get_process()`
        //    calls for untimed or unexpired slots (#449 kc-socket-syscalls-6).
        let mut lookup_calls = 0usize;
        let mut budget = 32usize;
        let woke = shard.check_timeouts_with_lookup(99, 199_999_999, &mut budget, |_pid| {
            lookup_calls += 1;
            Some(None)
        });
        assert_eq!(woke, 0);
        assert_eq!(
            lookup_calls, 0,
            "unexpired and untimed slots must NEVER call try_get_process()"
        );
        assert_eq!(shard.min_deadline_tick, 100);
        assert_eq!(shard.min_deadline_mono, 200_000_000);

        // 5. At tick=100, mono=199_999_999: ONLY pid 20_001 (tick deadline 100)
        //    has expired; high-res slot 20_002 (mono 200ms) and tick slot 10_000
        //    (tick 500) must NOT trigger a lookup.
        let mut looked_up_pids = alloc::vec::Vec::new();
        let mut budget = 32usize;
        let woke = shard.check_timeouts_with_lookup(100, 199_999_999, &mut budget, |pid| {
            looked_up_pids.push(pid);
            Some(None)
        });
        assert_eq!(woke, 1);
        assert_eq!(looked_up_pids.as_slice(), &[20_001]);
        assert_eq!(shard.timed_count, 2);
        assert_eq!(shard.min_deadline_tick, 500);
        assert_eq!(shard.min_deadline_mono, 200_000_000);

        // 6. Budget exhaustion preserves `min_deadline_*` so remaining expired
        //    waiters are caught on the next tick.
        let mut budget = 1usize;
        looked_up_pids.clear();
        let woke = shard.check_timeouts_with_lookup(600, 300_000_000, &mut budget, |pid| {
            looked_up_pids.push(pid);
            Some(None)
        });
        assert_eq!(woke, 1);
        assert_eq!(budget, 0);
        assert_eq!(shard.timed_count, 1);
        assert!(
            shard.min_deadline_tick != 0 || shard.min_deadline_mono != 0,
            "partial budget scan must retain non-zero min_deadline hint"
        );

        // Final tick drains the last expired slot and zeroes both deadline mins.
        let mut budget = 32usize;
        let woke = shard.check_timeouts_with_lookup(600, 300_000_000, &mut budget, |_| Some(None));
        assert_eq!(woke, 1);
        assert_eq!(shard.timed_count, 0);
        assert_eq!(shard.min_deadline_tick, 0);
        assert_eq!(shard.min_deadline_mono, 0);

        // 7. Bounded fallback helper honors expired deadline, closed queue, and
        //    epoch wakeups directly without spurious `Woken`.
        let wq = net::WaitQueue::new(mm::HeapClass::SocketObject);
        let ep0 = wq.wake_epoch();
        assert_eq!(
            sleep_current_bounded_step(
                999_999,
                &wq,
                Some(ep0),
                Some(crate::get_ticks()),
                None,
                SocketWaitMode::Interruptible,
            ),
            net::WaitOutcome::TimedOut
        );
        wq.wake_one();
        assert_eq!(
            sleep_current_bounded_step(
                999_999,
                &wq,
                Some(ep0),
                None,
                None,
                SocketWaitMode::Interruptible,
            ),
            net::WaitOutcome::Woken
        );
        wq.close();
        assert_eq!(
            sleep_current_bounded_step(
                999_999,
                &wq,
                Some(wq.wake_epoch()),
                None,
                None,
                SocketWaitMode::Interruptible,
            ),
            net::WaitOutcome::Closed
        );
    }

    #[test]
    fn block_wait_tick_fallback_expires_under_stalled_monotonic_clock() {
        let mut shard = SocketWaiterShard::new_boxed();
        let q_block: usize = 0xDEAD_B10C_0000;
        let q_posix: usize = 0xDEAD_B10C_0100;

        // Register a block wait (tick_fallback = true) and a normal high-res
        // POSIX wait (tick_fallback = false), both with an unreachable
        // monotonic deadline simulating a stalled CLOCK_MONOTONIC.
        assert!(shard.add_or_refresh_waiter_with_policy(
            q_block,
            30_001,
            1,
            0,
            true,
            Some(150),
            Some(u64::MAX),
            true,
        ));
        assert!(shard.add_or_refresh_waiter_with_policy(
            q_posix,
            30_002,
            1,
            0,
            true,
            Some(120),
            Some(u64::MAX),
            false,
        ));
        // Only the tick-fallback slot arms `min_deadline_tick`; the normal
        // high-res POSIX slot must NOT lower `min_deadline_tick`.
        assert_eq!(shard.min_deadline_tick, 150);
        assert_eq!(shard.min_deadline_mono, u64::MAX);

        // Before tick 150 with stalled mono=10: neither slot expires and hints stay intact.
        let mut budget = 32usize;
        let woke = shard.check_timeouts_with_lookup(149, 10, &mut budget, |_| Some(None));
        assert_eq!(woke, 0);
        assert_eq!(shard.min_deadline_tick, 150);
        assert_eq!(shard.min_deadline_mono, u64::MAX);

        // At tick 150 with stalled mono=10: ONLY the tick-fallback block slot
        // expires; the POSIX high-res slot remains queued without early expiry.
        let mut expired_pids = alloc::vec::Vec::new();
        let mut budget = 32usize;
        let woke = shard.check_timeouts_with_lookup(150, 10, &mut budget, |pid| {
            expired_pids.push(pid);
            Some(None)
        });
        assert_eq!(woke, 1);
        assert_eq!(expired_pids.as_slice(), &[30_001]);
        assert_eq!(shard.min_deadline_tick, 0);
        assert_eq!(shard.min_deadline_mono, u64::MAX);

        // Waiter-side expiry in bounded fallback honors tick_fallback even when
        // `deadline_mono` is stalled at `u64::MAX`.
        let wq = net::WaitQueue::new(mm::HeapClass::SocketObject);
        let ep0 = wq.wake_epoch();
        assert_eq!(
            sleep_current_bounded_step_with_policy(
                999_999,
                &wq,
                Some(ep0),
                Some(crate::get_ticks()),
                Some(u64::MAX),
                SocketWaitMode::Interruptible,
                true,
            ),
            net::WaitOutcome::TimedOut
        );
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn audit_449_unified_fd_resolution_covers_all_families_and_zero_re_lock_in_msg_dispatch() {
        use crate::process::{self, ConsoleFile, Process, ProcessNameSnapshot};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let [pid] = process::reserve_test_pids();
        let name = ProcessNameSnapshot::from_parts("audit-449-fd", "");
        let proc = Process::try_new_pcb(pid, 0, name, 120).expect("test process");
        struct RestorePid(ProcessId, Option<ProcessId>, ProcessArc);
        impl Drop for RestorePid {
            fn drop(&mut self) {
                process::set_current_pid(self.1);
                process::remove_process_for_test(self.0, &self.2);
            }
        }
        process::insert_process_for_test(pid, proc.clone());
        let _restore = RestorePid(pid, current_pid(), proc.clone());
        process::set_current_pid(Some(pid));
        proc.lock()
            .shared_credentials()
            .hosted_mutate_credentials(|c| {
                c.cap_effective = 1u64 << process::CAP_NET_RAW;
                c.cap_permitted = c.cap_effective;
            });

        // Open one socket of every supported family plus one non-socket FD.
        let inet_fd = sys_socket(AF_INET as i32, net::SocketType::SOCK_DGRAM as i32, 0)
            .expect("AF_INET") as i32;
        let unix_fd = sys_socket(AF_UNIX as i32, net::SocketType::SOCK_DGRAM as i32, 0)
            .expect("AF_UNIX") as i32;
        let nl_fd = sys_socket(
            AF_NETLINK as i32,
            net::SocketType::SOCK_DGRAM as i32,
            crate::netlink::NETLINK_ROUTE as i32,
        )
        .expect("AF_NETLINK") as i32;
        let pkt_fd = sys_socket(
            AF_PACKET as i32,
            3, // SOCK_RAW
            0,
        )
        .expect("AF_PACKET") as i32;
        let vsock_fd = sys_socket(
            drivers::virtio_vsock::AF_VSOCK as i32,
            net::SocketType::SOCK_STREAM as i32,
            0,
        )
        .expect("AF_VSOCK") as i32;
        let console_desc =
            FileDescriptor::try_new(ConsoleFile { readable: false }, mm::HeapClass::Vfs)
                .expect("console");
        let console_fd = proc
            .lock()
            .allocate_fd(console_desc)
            .expect("alloc console fd");

        // 1. Single-pass `resolve_socket_fd_unified` classifies ALL 5 families
        //    (including `AF_VSOCK`) as well as non-socket and invalid FDs.
        let r_inet = match resolve_socket_fd_unified(inet_fd, Some(&proc), true).expect("inet") {
            SocketFdLookup::Resolved(r @ ResolvedSocketFd::Inet { .. }) => r,
            _ => panic!("expected ResolvedSocketFd::Inet"),
        };
        let r_unix = match resolve_socket_fd_unified(unix_fd, Some(&proc), true).expect("unix") {
            SocketFdLookup::Resolved(r @ ResolvedSocketFd::Unix { .. }) => r,
            _ => panic!("expected ResolvedSocketFd::Unix"),
        };
        let r_nl = match resolve_socket_fd_unified(nl_fd, Some(&proc), true).expect("netlink") {
            SocketFdLookup::Resolved(r @ ResolvedSocketFd::Netlink { .. }) => r,
            _ => panic!("expected ResolvedSocketFd::Netlink"),
        };
        let r_pkt = match resolve_socket_fd_unified(pkt_fd, Some(&proc), true).expect("packet") {
            SocketFdLookup::Resolved(r @ ResolvedSocketFd::Packet { .. }) => r,
            _ => panic!("expected ResolvedSocketFd::Packet"),
        };
        let r_vsock = match resolve_socket_fd_unified(vsock_fd, Some(&proc), true).expect("vsock") {
            SocketFdLookup::Resolved(r @ ResolvedSocketFd::Vsock(_)) => r,
            _ => panic!("expected ResolvedSocketFd::Vsock"),
        };
        assert!(matches!(
            resolve_socket_fd_unified(console_fd, Some(&proc), false),
            Ok(SocketFdLookup::NotSocket)
        ));
        assert!(matches!(
            resolve_socket_fd_unified(-1, Some(&proc), false),
            Ok(SocketFdLookup::NotFound)
        ));

        // 2. Prove `sys_sendmsg_resolved`, `sys_recvmsg_resolved`, and
        //    `recv_socket_into_iovecs_resolved` perform ZERO `Process` lock
        //    acquisitions by holding `proc.lock()` across every family dispatch!
        //    (Because `spin::Mutex` is non-reentrant, any hidden `try_*_from_fd`,
        //    `resolve_*`, or `lsm_current_process_ctx` probe would deadlock.)
        {
            let _held_proc_lock = proc.lock();
            for resolved in [&r_inet, &r_unix, &r_nl, &r_pkt, &r_vsock] {
                assert_eq!(
                    sys_sendmsg_resolved(resolved, core::ptr::null(), 0),
                    Err(SyscallError::EFAULT)
                );
                assert_eq!(
                    sys_recvmsg_resolved(resolved, core::ptr::null_mut(), 0),
                    Err(SyscallError::EFAULT)
                );
            }
            // Non-blocking `recv_socket_into_iovecs_resolved` on empty UDP/Netlink/Packet
            // sockets returns `EAGAIN` with zero Process locks taken.
            let empty_iovs: [Iovec; 0] = [];
            assert_eq!(
                recv_socket_into_iovecs_resolved(&r_inet, &empty_iovs, 0, MSG_DONTWAIT, None, None,),
                Err(SyscallError::EAGAIN)
            );
            assert_eq!(
                recv_socket_into_iovecs_resolved(&r_nl, &empty_iovs, 0, MSG_DONTWAIT, None, None,),
                Err(SyscallError::EAGAIN)
            );
            assert_eq!(
                recv_socket_into_iovecs_resolved(&r_pkt, &empty_iovs, 0, MSG_DONTWAIT, None, None,),
                Err(SyscallError::EAGAIN)
            );
        }

        // 3. `sys_sendmmsg` / `sys_recvmmsg` reject bad/non-socket FDs and accept
        //    all 5 unified socket families cleanly for `vlen == 0`.
        assert_eq!(
            sys_sendmmsg(console_fd, core::ptr::null_mut(), 0, 0),
            Err(SyscallError::ENOTSOCK)
        );
        assert_eq!(
            sys_recvmmsg(
                console_fd,
                core::ptr::null_mut(),
                0,
                0,
                core::ptr::null_mut()
            ),
            Err(SyscallError::ENOTSOCK)
        );
        assert_eq!(
            sys_sendmmsg(-1, core::ptr::null_mut(), 0, 0),
            Err(SyscallError::EBADF)
        );
        for fd in [inet_fd, unix_fd, nl_fd, pkt_fd, vsock_fd] {
            assert_eq!(sys_sendmmsg(fd, core::ptr::null_mut(), 0, 0), Ok(0));
            assert_eq!(
                sys_recvmmsg(fd, core::ptr::null_mut(), 0, 0, core::ptr::null_mut()),
                Ok(0)
            );
        }

        drop(r_inet);
        drop(r_unix);
        drop(r_nl);
        drop(r_pkt);
        drop(r_vsock);
        for fd in [inet_fd, unix_fd, nl_fd, pkt_fd, vsock_fd, console_fd] {
            let removed = proc.lock().remove_fd(fd);
            drop(removed);
        }
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn audit_449_socket_wait_hooks_untimed_slot_cleanup_and_bounded_step_epoch() {
        extern crate std;
        use crate::process::{self, Process, ProcessNameSnapshot};
        use core::sync::atomic::Ordering;
        use net::SocketWaitHooks;

        mm::publish_heap_budgets();
        let _wait_serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu_serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        let [pid] = process::reserve_test_pids();
        let proc_arc = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("audit-449-wq", ""),
            120,
        )
        .expect("fixture pcb");

        struct Cleanup {
            pid: ProcessId,
            prev_pid: Option<ProcessId>,
            proc_arc: ProcessArc,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                *TEST_BOUNDED_STEP_AFTER_CONSUME_HOOK.lock() = None;
                process::set_current_pid(self.prev_pid);
                process::remove_process_for_test(self.pid, &self.proc_arc);
            }
        }
        process::insert_process_for_test(pid, proc_arc.clone());
        let _cleanup = Cleanup {
            pid,
            prev_pid: current_pid(),
            proc_arc: proc_arc.clone(),
        };
        process::set_current_pid(Some(pid));

        let count_queue_slots = |queue_addr: usize| -> usize {
            let (_, cell) = socket_waiter_shard_cell(queue_addr);
            let shard = cell.lock.lock();
            (0..shard.high_water)
                .filter(|&i| {
                    shard.slots[i].is_occupied() && shard.slots[i].queue_addr == queue_addr
                })
                .count()
        };

        // (a.1) Contended `try_wake_*` / consumed-signal wake transitions `proc.state`
        // out of `Blocked` while leaving the untimed waiter slot live in `SOCKET_WAITERS`.
        // `KernelSocketWaitHooks` must unconditionally remove that slot on break.
        {
            let wq = net::WaitQueue::new(mm::HeapClass::SocketObject);
            let queue_addr = &wq as *const _ as usize;
            let (_, cell) = socket_waiter_shard_cell(queue_addr);
            let baseline_entries = cell.lock.lock().total_entries();
            assert_eq!(count_queue_slots(queue_addr), 0);

            let waker_proc = proc_arc.clone();
            let outcome = std::thread::scope(|s| {
                let helper = s.spawn(move || {
                    loop {
                        let slot_live = count_queue_slots(queue_addr) == 1;
                        if slot_live {
                            let mut proc = waker_proc.lock();
                            if proc.state == ProcessState::Blocked {
                                // Simulate a consumed-signal / contended `try_wake_*`
                                // wake: wake `proc.state` WITHOUT clearing the untimed
                                // waiter slot from `SOCKET_WAITERS`.
                                proc.enter_ready_at(crate::get_ticks());
                                break;
                            }
                        }
                        std::thread::yield_now();
                    }
                });
                let res = KERNEL_SOCKET_WAIT_HOOKS.wait(&wq, None);
                helper.join().expect("contended wake helper");
                res
            });

            assert_eq!(outcome, net::WaitOutcome::Woken);
            assert_eq!(
                count_queue_slots(queue_addr),
                0,
                "untimed waiter slot must be removed unconditionally on non-Blocked break"
            );
            assert_eq!(
                cell.lock.lock().total_entries(),
                baseline_entries,
                "SOCKET_WAITERS shard must have zero leaked slots"
            );
            assert_eq!(
                proc_arc
                    .lock()
                    .active_socket_wait_gen
                    .load(Ordering::Acquire),
                0
            );
            proc_arc.lock().enter_running_at(crate::get_ticks());
        }

        // (a.2) Deliverable signal arriving while parked in untimed wait must abort
        // with `Interrupted` and leave zero waiter slots behind.
        {
            let wq = net::WaitQueue::new(mm::HeapClass::SocketObject);
            let queue_addr = &wq as *const _ as usize;
            let (_, cell) = socket_waiter_shard_cell(queue_addr);
            let baseline_entries = cell.lock.lock().total_entries();
            assert_eq!(count_queue_slots(queue_addr), 0);

            let sig_proc = proc_arc.clone();
            let outcome = std::thread::scope(|s| {
                let helper = s.spawn(move || loop {
                    let slot_live = count_queue_slots(queue_addr) == 1;
                    if slot_live {
                        let mut proc = sig_proc.lock();
                        if proc.state == ProcessState::Blocked {
                            proc.pending_signals.set(crate::signal::Signal::SIGUSR1);
                            break;
                        }
                    }
                    std::thread::yield_now();
                });
                let res = KERNEL_SOCKET_WAIT_HOOKS.wait(&wq, None);
                helper.join().expect("signal abort helper");
                res
            });

            assert_eq!(outcome, net::WaitOutcome::Interrupted);
            assert_eq!(
                count_queue_slots(queue_addr),
                0,
                "untimed waiter slot must be removed on signal-abort break"
            );
            assert_eq!(cell.lock.lock().total_entries(), baseline_entries);
            assert_eq!(
                proc_arc
                    .lock()
                    .active_socket_wait_gen
                    .load(Ordering::Acquire),
                0
            );
            {
                let mut proc = proc_arc.lock();
                proc.pending_signals.clear_all();
                proc.enter_running_at(crate::get_ticks());
            }
        }

        // (b) `sleep_current_bounded_step` with `expected_epoch = None` snapshots
        // `wake_epoch()` strictly BEFORE `try_consume_wakeup()`. A wakeup arriving
        // right after `try_consume_wakeup()` returns `false` must be observed as
        // `Woken` (and consumed) rather than being masked by a post-consume snapshot.
        {
            static HOOK_CALLS: core::sync::atomic::AtomicUsize =
                core::sync::atomic::AtomicUsize::new(0);
            fn wake_after_consume(q: &net::WaitQueue) {
                // lint-fetch-add: allow (hosted test hook invocation counter)
                HOOK_CALLS.fetch_add(1, Ordering::SeqCst);
                q.wake_one();
            }

            let wq = net::WaitQueue::new(mm::HeapClass::SocketObject);
            HOOK_CALLS.store(0, Ordering::SeqCst);
            *TEST_BOUNDED_STEP_AFTER_CONSUME_HOOK.lock() = Some(wake_after_consume);

            let outcome = sleep_current_bounded_step(
                pid,
                &wq,
                None,
                None,
                None,
                SocketWaitMode::Interruptible,
            );
            *TEST_BOUNDED_STEP_AFTER_CONSUME_HOOK.lock() = None;

            assert_eq!(
                HOOK_CALLS.load(Ordering::SeqCst),
                1,
                "test hook must fire once right after try_consume_wakeup() returns false"
            );
            assert_eq!(
                outcome,
                net::WaitOutcome::Woken,
                "concurrent wakeup across try_consume_wakeup() must never be missed"
            );
            assert!(
                !wq.try_consume_wakeup(),
                "detected concurrent wakeup must also consume its token on Woken exit"
            );

            // An already-pending wakeup before entry returns Woken immediately
            // without running past `try_consume_wakeup()`.
            wq.wake_one();
            HOOK_CALLS.store(0, Ordering::SeqCst);
            *TEST_BOUNDED_STEP_AFTER_CONSUME_HOOK.lock() = Some(wake_after_consume);
            assert_eq!(
                sleep_current_bounded_step(
                    pid,
                    &wq,
                    None,
                    None,
                    None,
                    SocketWaitMode::Interruptible,
                ),
                net::WaitOutcome::Woken
            );
            *TEST_BOUNDED_STEP_AFTER_CONSUME_HOOK.lock() = None;
            assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 0);
        }
    }

    #[test]
    fn issue_471_standard_sockopts_roundtrip_and_clamping() {
        mm::publish_heap_budgets();
        assert_eq!(SO_DONTROUTE, 5);
        assert_eq!(SO_NO_CHECK, 11);
        assert_eq!(SO_PRIORITY, 12);
        assert_eq!(SO_RCVLOWAT, 18);
        assert_eq!(SO_MARK, 36);
        assert_eq!(SO_BUSY_POLL, 46);
        assert_eq!(IP_FREEBIND, 15);
        assert_eq!(IP_TRANSPARENT, 19);

        struct ScopedSock(net::SocketArc);
        impl Drop for ScopedSock {
            fn drop(&mut self) {
                net::socket_table().close(self.0.id);
            }
        }
        let ctx = lsm::ProcessCtx::new(1, 1, 0, 0, 0, 0);
        let sock_guard = ScopedSock(
            net::socket_table()
                .create_tcp_socket_in_domain(
                    net::SocketDomain::Inet4,
                    net::SocketLabel {
                        creator: ctx,
                        secmark: 0,
                    },
                    cap::NamespaceId(0),
                )
                .expect("socket"),
        );
        let sock = &sock_guard.0;

        let get_i32 = |level: i32, opt: i32| -> i32 {
            let mut out = 0i32;
            dispatch_inet_getsockopt(sock, level, opt, 4, |data| {
                out = i32::from_ne_bytes(data[..4].try_into().unwrap());
                Ok(0)
            })
            .expect("getsockopt");
            out
        };

        // Defaults match Linux x86-64.
        assert_eq!(get_i32(SOL_SOCKET, SO_DONTROUTE), 0);
        assert_eq!(get_i32(SOL_SOCKET, SO_NO_CHECK), 0);
        assert_eq!(get_i32(SOL_SOCKET, SO_PRIORITY), 0);
        assert_eq!(get_i32(SOL_SOCKET, SO_RCVLOWAT), 1);
        assert_eq!(get_i32(SOL_SOCKET, SO_MARK), 0);
        assert_eq!(get_i32(SOL_SOCKET, SO_BUSY_POLL), 0);
        assert_eq!(get_i32(IPPROTO_IP, IP_FREEBIND), 0);
        assert_eq!(get_i32(IPPROTO_IP, IP_TRANSPARENT), 0);

        // Mutations & SO_RCVLOWAT Linux clamping (0 -> 1, negative -> i32::MAX).
        sock.set_dontroute(true);
        sock.set_no_check(true);
        sock.set_priority(6);
        sock.set_rcvlowat(0);
        assert_eq!(get_i32(SOL_SOCKET, SO_RCVLOWAT), 1);
        sock.set_rcvlowat(-5);
        assert_eq!(get_i32(SOL_SOCKET, SO_RCVLOWAT), i32::MAX);
        sock.set_rcvlowat(512);
        sock.set_mark(0x1234);
        sock.set_busy_poll(50);
        sock.set_ip_freebind(true);
        sock.set_ip_transparent(true);

        assert_eq!(get_i32(SOL_SOCKET, SO_DONTROUTE), 1);
        assert_eq!(get_i32(SOL_SOCKET, SO_NO_CHECK), 1);
        assert_eq!(get_i32(SOL_SOCKET, SO_PRIORITY), 6);
        assert_eq!(get_i32(SOL_SOCKET, SO_RCVLOWAT), 512);
        assert_eq!(get_i32(SOL_SOCKET, SO_MARK), 0x1234);
        assert_eq!(get_i32(SOL_SOCKET, SO_BUSY_POLL), 50);
        assert_eq!(get_i32(IPPROTO_IP, IP_FREEBIND), 1);
        assert_eq!(get_i32(IPPROTO_IP, IP_TRANSPARENT), 1);

        // Fast-path dispatch agrees with slow path for fast getsockopt options.
        for (opt, expected) in [
            (SO_DONTROUTE, 1),
            (SO_NO_CHECK, 1),
            (SO_PRIORITY, 6),
            (SO_RCVLOWAT, 512),
            (SO_MARK, 0x1234),
            (SO_BUSY_POLL, 50),
        ] {
            assert!(is_fast_getsockopt_option(SOL_SOCKET, opt));
            let fast_out = core::cell::Cell::new(0i32);
            dispatch_fast_inet_getsockopt(sock, SOL_SOCKET, opt, 4, |data| {
                fast_out.set(i32::from_ne_bytes(data[..4].try_into().unwrap()));
                Ok(0)
            })
            .expect("fast handled")
            .expect("fast ok");
            assert_eq!(fast_out.get(), expected);
        }

        // SO_NO_CHECK produces a zero UDPv4 checksum (RFC 768) while default
        // computes a non-zero checksum.
        let udp_sock = ScopedSock(
            net::socket_table()
                .create_udp_socket_in_domain(
                    net::SocketDomain::Inet4,
                    net::SocketLabel {
                        creator: ctx,
                        secmark: 0,
                    },
                    cap::NamespaceId(0),
                )
                .expect("udp socket"),
        );
        let dgram_checked = net::socket_table()
            .send_to_udp_with_bind_ip(
                &udp_sock.0,
                &ctx,
                cap::CapId::from_parts(1, 0),
                net::Ipv4Addr::LOCALHOST,
                net::Ipv4Addr::LOCALHOST,
                net::Ipv4Addr::LOCALHOST,
                9999,
                b"hello",
            )
            .expect("checked udp datagram");
        assert_ne!(&dgram_checked[6..8], &[0, 0]);
        udp_sock.0.set_no_check(true);
        let dgram_unchecked = net::socket_table()
            .send_to_udp_with_bind_ip(
                &udp_sock.0,
                &ctx,
                cap::CapId::from_parts(1, 0),
                net::Ipv4Addr::LOCALHOST,
                net::Ipv4Addr::LOCALHOST,
                net::Ipv4Addr::LOCALHOST,
                9999,
                b"hello",
            )
            .expect("unchecked udp datagram");
        assert_eq!(&dgram_unchecked[6..8], &[0, 0]);
        let (rx_hdr, rx_body) = net::udp::parse_udp_allow_zero_checksum(
            &dgram_unchecked,
            net::Ipv4Addr::LOCALHOST,
            net::Ipv4Addr::LOCALHOST,
        )
        .expect("RFC 768 RX path must accept SO_NO_CHECK zero checksum");
        assert_eq!(rx_hdr.checksum, 0);
        assert_eq!(rx_body, b"hello");
    }

    #[test]
    #[cfg(all(feature = "host_harness", not(target_os = "none")))]
    fn issue_471_setsockopt_capability_and_busy_poll_validation() {
        use crate::process::{self, Process, ProcessNameSnapshot};

        mm::publish_heap_budgets();
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();

        let [pid] = process::reserve_test_pids::<1>();
        let proc_arc = Process::try_new_pcb(
            pid,
            0,
            ProcessNameSnapshot::from_parts("sockopt-caps", ""),
            120,
        )
        .expect("test process");
        struct Cleanup {
            pid: ProcessId,
            saved_pid: Option<ProcessId>,
            proc_arc: ProcessArc,
            sock_id: Option<u64>,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                process::set_current_pid(self.saved_pid);
                if let Some(id) = self.sock_id.take() {
                    net::socket_table().close(id);
                }
                process::remove_process_for_test(self.pid, &self.proc_arc);
            }
        }
        process::insert_process_for_test(pid, Arc::clone(&proc_arc));
        let mut cleanup = Cleanup {
            pid,
            saved_pid: current_pid(),
            proc_arc: Arc::clone(&proc_arc),
            sock_id: None,
        };
        process::set_current_pid(Some(pid));

        let ctx = lsm::ProcessCtx::new(pid, pid, 1000, 1000, 1000, 1000);
        let sock = net::socket_table()
            .create_tcp_socket_in_domain(
                net::SocketDomain::Inet4,
                net::SocketLabel {
                    creator: ctx,
                    secmark: 0,
                },
                cap::NamespaceId(0),
            )
            .expect("tcp socket");
        cleanup.sock_id = Some(sock.id);

        let set_caps = |eff: u64| {
            proc_arc
                .lock()
                .shared_credentials()
                .hosted_mutate_credentials(|c| {
                    c.uid = 1000;
                    c.euid = 1000;
                    c.suid = 1000;
                    c.fsuid = 1000;
                    c.gid = 1000;
                    c.egid = 1000;
                    c.sgid = 1000;
                    c.fsgid = 1000;
                    c.cap_effective = eff;
                    c.cap_permitted = eff;
                });
        };

        // Privileged options MUST bypass the fast setsockopt table; SO_BUSY_POLL is on fast path.
        assert!(!is_fast_setsockopt_option(SOL_SOCKET, SO_PRIORITY));
        assert!(!is_fast_setsockopt_option(SOL_SOCKET, SO_MARK));
        assert!(!is_fast_setsockopt_option(IPPROTO_IP, IP_TRANSPARENT));
        assert!(is_fast_setsockopt_option(SOL_SOCKET, SO_BUSY_POLL));

        // 1. Unprivileged caller (no CAP_NET_ADMIN / CAP_NET_RAW):
        set_caps(0);
        assert!(!crate::net_namespace::current_has_net_admin());
        assert!(!crate::net_namespace::current_has_net_raw());

        // SO_PRIORITY: 6 ok; 7 and -1 fail EPERM.
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_PRIORITY, || Ok(6)),
            Some(Ok(0))
        );
        assert_eq!(sock.priority(), 6);
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_PRIORITY, || Ok(7)),
            Some(Err(SyscallError::EPERM))
        );
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_PRIORITY, || Ok(-1)),
            Some(Err(SyscallError::EPERM))
        );
        assert_eq!(sock.priority(), 6);

        // SO_MARK & IP_TRANSPARENT fail EPERM unprivileged.
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_MARK, || Ok(0x55)),
            Some(Err(SyscallError::EPERM))
        );
        assert_eq!(sock.mark(), 0);
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, IPPROTO_IP, IP_TRANSPARENT, || {
                Ok(1)
            }),
            Some(Err(SyscallError::EPERM))
        );
        assert!(!sock.ip_transparent());

        // 2. CAP_NET_ADMIN permits SO_PRIORITY=7, SO_MARK, and IP_TRANSPARENT.
        set_caps(1u64 << process::CAP_NET_ADMIN);
        assert!(crate::net_namespace::current_has_net_admin());
        assert!(!crate::net_namespace::current_has_net_raw());

        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_PRIORITY, || Ok(7)),
            Some(Ok(0))
        );
        assert_eq!(sock.priority(), 7);
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_MARK, || Ok(0x1111)),
            Some(Ok(0))
        );
        assert_eq!(sock.mark(), 0x1111);
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, IPPROTO_IP, IP_TRANSPARENT, || {
                Ok(1)
            }),
            Some(Ok(0))
        );
        assert!(sock.ip_transparent());

        // 3. CAP_NET_RAW alone permits SO_MARK and IP_TRANSPARENT, but NOT SO_PRIORITY=7.
        set_caps(1u64 << process::CAP_NET_RAW);
        assert!(!crate::net_namespace::current_has_net_admin());
        assert!(crate::net_namespace::current_has_net_raw());

        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_PRIORITY, || Ok(7)),
            Some(Err(SyscallError::EPERM))
        );
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_MARK, || Ok(0x2222)),
            Some(Ok(0))
        );
        assert_eq!(sock.mark(), 0x2222);
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, IPPROTO_IP, IP_TRANSPARENT, || {
                Ok(0)
            }),
            Some(Ok(0))
        );
        assert!(!sock.ip_transparent());
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, IPPROTO_IP, IP_TRANSPARENT, || {
                Ok(1)
            }),
            Some(Ok(0))
        );
        assert!(sock.ip_transparent());

        // 4. SO_BUSY_POLL: -1 fails EINVAL on BOTH slow and fast paths; >= 0 succeeds on both.
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_BUSY_POLL, || Ok(-1)),
            Some(Err(SyscallError::EINVAL))
        );
        assert_eq!(
            dispatch_fast_inet_setsockopt_i32(&sock, SOL_SOCKET, SO_BUSY_POLL, || Ok(-1)),
            Some(Err(SyscallError::EINVAL))
        );
        assert_eq!(sock.busy_poll(), 0);
        assert_eq!(
            dispatch_slow_inet_setsockopt_validated_i32(&sock, SOL_SOCKET, SO_BUSY_POLL, || Ok(25)),
            Some(Ok(0))
        );
        assert_eq!(sock.busy_poll(), 25);
        assert_eq!(
            dispatch_fast_inet_setsockopt_i32(&sock, SOL_SOCKET, SO_BUSY_POLL, || Ok(75)),
            Some(Ok(0))
        );
        assert_eq!(sock.busy_poll(), 75);
    }
}
