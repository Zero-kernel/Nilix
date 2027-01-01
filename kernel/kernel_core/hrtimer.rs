// SPDX-License-Identifier: MIT
//! High-resolution nanosecond per-CPU timer core (`hrtimer`).
//!
//! Mirrors Linux's `kernel/time/hrtimer.c`:
//! - Per-CPU cache-line-aligned timer bases (`MAX_CPUS`) with zero heap allocation
//!   on the start/cancel/interrupt hot paths (safe from hard-IRQ context without
//!   ever touching the global allocator lock).
//! - O(log N) binary min-heap per CPU ordered by `(soft_expires_ns, id)`, plus
//!   range/slack coalescing (`soft_expires_ns..=hard_expires_ns`) so nearby
//!   timers batch into a single LAPIC TSC-deadline one-shot interrupt.
//! - Lock-free per-CPU `next_expiry_ns: AtomicU64` (`u64::MAX` when empty) for
//!   O(1) `NO_HZ_IDLE` next-wakeup queries and LAPIC one-shot reprogramming.
//! - Generation-tagged [`HrTimerId`] handles that eliminate slot-reuse ABA races,
//!   and lock-outside callback execution with `running_id` + `cancel_requested`
//!   synchronization so callbacks can re-arm or cancel timers without deadlocking.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::{Mutex, Once};

/// Maximum concurrent active hrtimers per CPU (zero-alloc fixed slab + min-heap in `.bss`).
pub const HRTIMERS_PER_CPU: usize = 256;

/// Default timer slack (50 microseconds) for range coalescing on user sleeps.
pub const DEFAULT_TIMER_SLACK_NS: u64 = 50_000;

/// Clock domain for an [`HrTimerId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HrTimerClock {
    /// Monotonic nanoseconds since boot (`time::monotonic_ns()`).
    Monotonic,
    /// Boottime nanoseconds (identical to monotonic in current kernel).
    Boottime,
    /// Realtime wall-clock nanoseconds (`time::realtime_ns()`).
    Realtime,
}

/// Expiry interpretation mode for [`hrtimer_start_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HrTimerMode {
    /// Absolute timestamp on the selected clock.
    Abs,
    /// Relative offset from "now" on the selected clock.
    Rel,
}

/// Return value from an hrtimer expiry callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HrTimerRestart {
    /// One-shot timer: do not re-arm after this expiry.
    NoRestart,
    /// Periodic / re-armed timer: re-insert with a new soft monotonic expiry
    /// (preserving the timer's configured `slack_ns`).
    Restart { next_soft_expires_ns: u64 },
}

/// Result of cancelling an hrtimer via [`hrtimer_try_to_cancel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HrTimerCancelResult {
    /// Timer was pending in the heap and has been removed before firing.
    Cancelled,
    /// Timer was not active (already fired, already cancelled, or invalid ID).
    NotActive,
    /// Timer callback is currently executing on its CPU; `cancel_requested` has
    /// been latched so a `Restart` return will not re-arm it.
    Running,
}

/// Errors returned when arming a new hrtimer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HrTimerError {
    /// Target CPU index is out of range (`>= cpu_local::MAX_CPUS`).
    InvalidCpu,
    /// Per-CPU hrtimer slab (`HRTIMERS_PER_CPU`) is full.
    NoSpace,
}

/// Generation-tagged opaque handle identifying an armed hrtimer instance.
///
/// Encoding: `[gen: u32 (bits 32..64) | cpu: u16 (bits 16..32) | slot: u16 (bits 0..16)]`.
/// Always non-zero for any valid timer (`gen >= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HrTimerId(u64);

impl HrTimerId {
    #[inline]
    const fn pack(cpu: usize, slot: usize, gen: u32) -> Self {
        Self(((gen as u64) << 32) | (((cpu as u16) as u64) << 16) | ((slot as u16) as u64))
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn cpu(self) -> usize {
        ((self.0 >> 16) & 0xffff) as usize
    }

    #[inline]
    const fn slot(self) -> usize {
        (self.0 & 0xffff) as usize
    }

    #[inline]
    const fn generation(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

/// Hard-IRQ-safe hrtimer expiry callback signature.
///
/// Arguments: `(timer_id, cpu_id, arg)`.
///
/// # Safety / Context Contract
/// Invoked from timer hard-IRQ context with the per-CPU hrtimer base lock
/// released. Callbacks MUST be lock-free or strictly IRQ-safe and MUST NOT
/// sleep or acquire heap-allocator / process-table locks.
pub type HrTimerCallback = fn(HrTimerId, usize, u64) -> HrTimerRestart;

/// Architecture-level one-shot reprogramming hooks (registered by `kernel/src/main.rs`).
#[derive(Clone, Copy)]
pub struct HrTimerArchHooks {
    /// Program the local CPU's LAPIC TSC-deadline one-shot timer to fire no
    /// later than `delta_ns` nanoseconds from now. Must be called with local
    /// IRQs disabled on `cpu`. Returns `true` if the hardware timer was armed.
    pub program_oneshot_ns: fn(cpu: usize, delta_ns: u64) -> bool,
    /// Wake a remote CPU (e.g. via reschedule IPI) so it reprograms its own
    /// LAPIC TSC-deadline timer for a newly armed remote hrtimer.
    pub kick_remote_cpu: fn(target_cpu: usize),
    /// Returns `true` if `cpu` currently runs in high-resolution LAPIC
    /// TSC-deadline one-shot mode.
    pub is_highres_cpu: fn(cpu: usize) -> bool,
}

static ARCH_HOOKS: Once<HrTimerArchHooks> = Once::new();

/// Register architecture one-shot timer reprogramming hooks during boot.
pub fn register_arch_hooks(hooks: HrTimerArchHooks) {
    ARCH_HOOKS.call_once(|| hooks);
}

/// Returns `true` if the executing CPU has BOTH a continuously advancing
/// sub-millisecond monotonic clocksource (HPET or calibrated invariant TSC)
/// AND LAPIC TSC-deadline one-shot hrtimer support active.
#[inline]
pub fn is_highres_active() -> bool {
    if !crate::time::has_subms_monotonic_clock() {
        return false;
    }
    let cpu = current_cpu_index();
    ARCH_HOOKS
        .get()
        .is_some_and(|hooks| (hooks.is_highres_cpu)(cpu))
}

/// Snapshot of per-CPU or aggregate hrtimer telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HrTimerStats {
    pub active_timers: usize,
    pub next_expiry_ns: u64,
    pub started: u64,
    pub expired: u64,
    pub cancelled: u64,
    pub restarted: u64,
    pub coalesced_batch_fires: u64,
    pub reprogram_calls: u64,
    pub remote_kicks: u64,
}

/// All-zero `.bss` encoding for heap position: `0` = not in heap, `pos + 1` = index `pos`.
const HEAP_POS_NONE: u16 = 0;

/// All-zero `.bss` encoding for optional nanosecond deadlines:
/// `u64::MAX` ("empty / none") maps to bit pattern `0`, and every concrete
/// deadline `ns in 0..u64::MAX` maps losslessly to `ns + 1`.
#[inline]
const fn encode_expiry_raw(ns: u64) -> u64 {
    ns.wrapping_add(1)
}

#[inline]
const fn decode_expiry_raw(raw: u64) -> u64 {
    raw.wrapping_sub(1)
}

#[derive(Clone, Copy)]
struct HrTimerSlot {
    active: bool,
    in_heap: bool,
    generation: u32,
    /// `0` = not in heap, `pos + 1` = heap index `pos` (all-zero `.bss` default).
    heap_pos_plus1: u16,
    soft_expires_ns: u64,
    hard_expires_ns: u64,
    slack_ns: u64,
    callback: Option<HrTimerCallback>,
    arg: u64,
}

impl HrTimerSlot {
    const fn empty() -> Self {
        Self {
            active: false,
            in_heap: false,
            generation: 0,
            heap_pos_plus1: HEAP_POS_NONE,
            soft_expires_ns: 0,
            hard_expires_ns: 0,
            slack_ns: 0,
            callback: None,
            arg: 0,
        }
    }

    #[inline]
    const fn heap_pos(&self) -> Option<usize> {
        if self.heap_pos_plus1 == HEAP_POS_NONE {
            None
        } else {
            Some((self.heap_pos_plus1 - 1) as usize)
        }
    }

    #[inline]
    fn set_heap_pos(&mut self, pos: usize) {
        debug_assert!(pos < HRTIMERS_PER_CPU);
        self.heap_pos_plus1 = (pos + 1) as u16;
    }

    #[inline]
    fn clear_heap_pos(&mut self) {
        self.heap_pos_plus1 = HEAP_POS_NONE;
    }
}

/// Overflow wakeups have no callback data or cancellation handle. One
/// reschedule suffices for all sleepers sharing a hard deadline. Keep the
/// nearest distinct deadlines exact and bound the cost of every IRQ.
const OVERFLOW_DEADLINES: usize = 16;
const OVERFLOW_TICK_NS: u64 = 1_000_000;

struct OverflowWakeups {
    deadlines: [u64; OVERFLOW_DEADLINES],
    len: usize,
    /// If even the sorted array fills, preserve the first and last spilled
    /// deadlines. Between them, keep a 1 ms tick instead of going tickless.
    spill_next_raw: u64,
    spill_until_ns: u64,
}

impl OverflowWakeups {
    const fn new() -> Self {
        Self {
            deadlines: [0; OVERFLOW_DEADLINES],
            len: 0,
            spill_next_raw: 0,
            spill_until_ns: 0,
        }
    }

    fn next_ns(&self) -> u64 {
        let spill = decode_expiry_raw(self.spill_next_raw);
        if self.len == 0 {
            spill
        } else {
            self.deadlines[0].min(spill)
        }
    }

    fn arm(&mut self, ns: u64) {
        let Err(pos) = self.deadlines[..self.len].binary_search(&ns) else {
            return;
        };
        if self.len == OVERFLOW_DEADLINES {
            let spill = ns.max(self.deadlines[self.len - 1]);
            self.spill_next_raw =
                encode_expiry_raw(decode_expiry_raw(self.spill_next_raw).min(spill));
            self.spill_until_ns = self.spill_until_ns.max(spill);
            if pos == self.len {
                return;
            }
            self.len -= 1;
        }
        self.deadlines.copy_within(pos..self.len, pos + 1);
        self.deadlines[pos] = ns;
        self.len += 1;
    }

    fn expire_due(&mut self, now_ns: u64) -> bool {
        let due = self.deadlines[..self.len].partition_point(|&ns| ns <= now_ns);
        if due != 0 {
            self.deadlines.copy_within(due..self.len, 0);
            self.len -= due;
        }
        if self.spill_next_raw == 0 || decode_expiry_raw(self.spill_next_raw) > now_ns {
            return due != 0;
        }
        if now_ns >= self.spill_until_ns {
            self.spill_next_raw = 0;
            self.spill_until_ns = 0;
        } else {
            let next = now_ns
                .saturating_add(OVERFLOW_TICK_NS)
                .min(self.spill_until_ns);
            self.spill_next_raw = encode_expiry_raw(next);
        }
        true
    }
}

struct HrTimerQueue {
    slots: [HrTimerSlot; HRTIMERS_PER_CPU],
    /// Binary min-heap of slot indices ordered by `(soft_expires_ns, slot_index)`.
    heap: [u16; HRTIMERS_PER_CPU],
    heap_len: usize,
    /// Timer ID whose callback is currently executing outside the base lock (`0` if none).
    running_id: u64,
    /// Set by `hrtimer_try_to_cancel` if a cancel arrived while `running_id` was executing.
    running_cancel_requested: bool,
    overflow: OverflowWakeups,
    started: u64,
    expired: u64,
    cancelled: u64,
    restarted: u64,
    coalesced_batch_fires: u64,
    reprogram_calls: u64,
    remote_kicks: u64,
}

impl HrTimerQueue {
    const fn new() -> Self {
        Self {
            slots: [HrTimerSlot::empty(); HRTIMERS_PER_CPU],
            heap: [0u16; HRTIMERS_PER_CPU],
            heap_len: 0,
            running_id: 0,
            running_cancel_requested: false,
            overflow: OverflowWakeups::new(),
            started: 0,
            expired: 0,
            cancelled: 0,
            restarted: 0,
            coalesced_batch_fires: 0,
            reprogram_calls: 0,
            remote_kicks: 0,
        }
    }

    #[inline]
    fn key_less(&self, a_slot: usize, b_slot: usize) -> bool {
        let a = &self.slots[a_slot];
        let b = &self.slots[b_slot];
        (a.soft_expires_ns, a.generation, a_slot) < (b.soft_expires_ns, b.generation, b_slot)
    }

    #[inline]
    fn heap_swap(&mut self, i: usize, j: usize) {
        self.heap.swap(i, j);
        let si = self.heap[i] as usize;
        let sj = self.heap[j] as usize;
        self.slots[si].set_heap_pos(i);
        self.slots[sj].set_heap_pos(j);
    }

    fn sift_up(&mut self, mut pos: usize) {
        while pos > 0 {
            let parent = (pos - 1) / 2;
            let cur_slot = self.heap[pos] as usize;
            let parent_slot = self.heap[parent] as usize;
            if self.key_less(cur_slot, parent_slot) {
                self.heap_swap(pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    fn sift_down(&mut self, mut pos: usize) {
        loop {
            let left = pos * 2 + 1;
            if left >= self.heap_len {
                break;
            }
            let right = left + 1;
            let mut smallest = left;
            if right < self.heap_len
                && self.key_less(self.heap[right] as usize, self.heap[left] as usize)
            {
                smallest = right;
            }
            if self.key_less(self.heap[smallest] as usize, self.heap[pos] as usize) {
                self.heap_swap(pos, smallest);
                pos = smallest;
            } else {
                break;
            }
        }
    }

    fn heap_push(&mut self, slot_idx: usize) {
        debug_assert!(self.heap_len < HRTIMERS_PER_CPU);
        let pos = self.heap_len;
        self.heap[pos] = slot_idx as u16;
        self.slots[slot_idx].set_heap_pos(pos);
        self.slots[slot_idx].in_heap = true;
        self.heap_len += 1;
        self.sift_up(pos);
    }

    fn heap_remove_at(&mut self, pos: usize) -> usize {
        debug_assert!(pos < self.heap_len);
        let removed_slot = self.heap[pos] as usize;
        self.slots[removed_slot].in_heap = false;
        self.slots[removed_slot].clear_heap_pos();
        self.heap_len -= 1;
        if pos < self.heap_len {
            let moved_slot = self.heap[self.heap_len] as usize;
            self.heap[pos] = moved_slot as u16;
            self.slots[moved_slot].set_heap_pos(pos);
            self.sift_up(pos);
            if let Some(new_pos) = self.slots[moved_slot].heap_pos() {
                self.sift_down(new_pos);
            }
        }
        removed_slot
    }

    #[inline]
    fn peek_min_slot(&self) -> Option<usize> {
        if self.heap_len == 0 {
            None
        } else {
            Some(self.heap[0] as usize)
        }
    }

    /// Compute the earliest hard expiry (`min(hard_expires_ns)`) across all
    /// heap-resident timers and overflow wakeups (`u64::MAX` when empty).
    ///
    /// Using `min(hard_expires_ns)` for hardware programming enables range
    /// coalescing: when the interrupt fires at `min(hard_expires_ns)`, every
    /// timer whose `soft_expires_ns <= now_ns` expires in the same IRQ.
    fn compute_next_hard_expiry_ns(&self) -> u64 {
        let mut earliest = self.overflow.next_ns();
        for &slot_u16 in &self.heap[..self.heap_len] {
            let h = self.slots[slot_u16 as usize].hard_expires_ns;
            if h < earliest {
                earliest = h;
            }
        }
        earliest
    }

    fn alloc_slot(&self) -> Option<usize> {
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.active {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    fn next_generation(prev: u32) -> u32 {
        let next = prev.wrapping_add(1);
        if next == 0 {
            1
        } else {
            next
        }
    }
}

/// Cache-line-aligned per-CPU hrtimer base (all-zero `.bss` initial state).
#[repr(align(64))]
struct HrTimerCpuBase {
    /// Lock-free mirror of the earliest hard deadline on this CPU, encoded via
    /// `encode_expiry_raw` (`0` = `u64::MAX` / empty).
    next_expiry_raw: AtomicU64,
    /// IRQ-masked spinlock protecting the per-CPU slab and min-heap.
    queue: Mutex<HrTimerQueue>,
}

impl HrTimerCpuBase {
    const fn new() -> Self {
        Self {
            next_expiry_raw: AtomicU64::new(encode_expiry_raw(u64::MAX)),
            queue: Mutex::new(HrTimerQueue::new()),
        }
    }

    #[inline]
    fn load_next_expiry_ns(&self, order: Ordering) -> u64 {
        decode_expiry_raw(self.next_expiry_raw.load(order))
    }

    #[inline]
    fn store_next_expiry_ns(&self, ns: u64, order: Ordering) {
        self.next_expiry_raw.store(encode_expiry_raw(ns), order);
    }
}

static HRTIMER_BASES: [HrTimerCpuBase; cpu_local::MAX_CPUS] =
    [const { HrTimerCpuBase::new() }; cpu_local::MAX_CPUS];

/// Execute `f` with local interrupts disabled (no-op on hosted unit tests).
#[inline]
fn with_irq_disabled<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        x86_64::instructions::interrupts::without_interrupts(f)
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        f()
    }
}

#[inline]
fn current_cpu_index() -> usize {
    #[cfg(all(target_arch = "x86_64", not(feature = "host_harness")))]
    {
        cpu_local::current_cpu_id()
    }
    #[cfg(not(all(target_arch = "x86_64", not(feature = "host_harness"))))]
    {
        0
    }
}

/// Convert a `(clock, mode, value_ns)` specification into an absolute monotonic
/// nanosecond timestamp relative to `now_mono_ns`.
#[inline]
pub fn resolve_expiry_mono_ns(
    clock: HrTimerClock,
    mode: HrTimerMode,
    value_ns: u64,
    now_mono_ns: u64,
) -> u64 {
    match mode {
        HrTimerMode::Rel => now_mono_ns.saturating_add(value_ns),
        HrTimerMode::Abs => match clock {
            HrTimerClock::Monotonic | HrTimerClock::Boottime => value_ns,
            HrTimerClock::Realtime => value_ns.saturating_sub(crate::time::wall_clock_offset_ns()),
        },
    }
}

/// Lock-free query for the earliest pending hrtimer hard deadline (in monotonic
/// nanoseconds) on `cpu`, or `u64::MAX` if no hrtimer is queued on `cpu`.
///
/// Safe to call from `NO_HZ_IDLE` (`next_idle_wake_delta_ns`) and hard-IRQ context.
#[inline]
pub fn next_expiry_ns(cpu: usize) -> u64 {
    if cpu >= cpu_local::MAX_CPUS {
        return u64::MAX;
    }
    HRTIMER_BASES[cpu].load_next_expiry_ns(Ordering::Acquire)
}

/// Start a nanosecond hrtimer on `target_cpu` with soft monotonic deadline
/// `soft_expires_ns` and coalescing slack `slack_ns` (`hard = soft + slack`).
///
/// If the new timer moves `target_cpu`'s earliest deadline earlier, immediately
/// reprograms the local CPU's LAPIC TSC-deadline one-shot timer (or kicks
/// `target_cpu` via reschedule IPI if armed cross-CPU).
pub fn hrtimer_start_on_cpu(
    target_cpu: usize,
    soft_expires_ns: u64,
    slack_ns: u64,
    callback: HrTimerCallback,
    arg: u64,
    now_mono_ns: u64,
) -> Result<HrTimerId, HrTimerError> {
    if target_cpu >= cpu_local::MAX_CPUS {
        return Err(HrTimerError::InvalidCpu);
    }
    // Clamp below `u64::MAX` so armed deadlines never collide with the
    // all-zero `encode_expiry_raw(u64::MAX) == 0` empty sentinel.
    let hard_expires_ns = soft_expires_ns.saturating_add(slack_ns).min(u64::MAX - 1);

    let (id, reprogram_delta_ns, kick_remote) = with_irq_disabled(|| {
        let base = &HRTIMER_BASES[target_cpu];
        let mut q = base.queue.lock();
        let Some(slot_idx) = q.alloc_slot() else {
            return Err(HrTimerError::NoSpace);
        };
        let prev_next = base.load_next_expiry_ns(Ordering::Relaxed);
        let gen = HrTimerQueue::next_generation(q.slots[slot_idx].generation);
        let slot = &mut q.slots[slot_idx];
        slot.active = true;
        slot.in_heap = false;
        slot.generation = gen;
        slot.clear_heap_pos();
        slot.soft_expires_ns = soft_expires_ns;
        slot.hard_expires_ns = hard_expires_ns;
        slot.slack_ns = slack_ns;
        slot.callback = Some(callback);
        slot.arg = arg;

        q.heap_push(slot_idx);
        q.started = q.started.saturating_add(1);
        let new_next = q.compute_next_hard_expiry_ns();
        base.store_next_expiry_ns(new_next, Ordering::Release);

        let moved_earlier = new_next < prev_next;
        let local_cpu = current_cpu_index();
        let mut reprogram_delta = None;
        let mut need_remote_kick = false;
        if moved_earlier {
            if target_cpu == local_cpu {
                let delta = new_next.saturating_sub(now_mono_ns);
                reprogram_delta = Some(delta);
                q.reprogram_calls = q.reprogram_calls.saturating_add(1);
            } else {
                need_remote_kick = true;
                q.remote_kicks = q.remote_kicks.saturating_add(1);
            }
        }
        drop(q);

        // Program local CPU's LAPIC TSC-deadline while local IRQs are still
        // disabled so a racing local timer IRQ cannot observe a stale deadline.
        if let Some(delta_ns) = reprogram_delta {
            if let Some(hooks) = ARCH_HOOKS.get() {
                let _ = (hooks.program_oneshot_ns)(target_cpu, delta_ns);
            }
        }

        Ok((
            HrTimerId::pack(target_cpu, slot_idx, gen),
            reprogram_delta,
            need_remote_kick,
        ))
    })?;

    let _ = reprogram_delta_ns;
    if kick_remote {
        if let Some(hooks) = ARCH_HOOKS.get() {
            (hooks.kick_remote_cpu)(target_cpu);
        }
    }
    Ok(id)
}

/// Start a nanosecond hrtimer on the currently executing CPU using `(clock, mode)`.
pub fn hrtimer_start_range_ns(
    clock: HrTimerClock,
    mode: HrTimerMode,
    value_ns: u64,
    slack_ns: u64,
    callback: HrTimerCallback,
    arg: u64,
) -> Result<HrTimerId, HrTimerError> {
    let now_mono = crate::time::monotonic_ns();
    let soft_mono = resolve_expiry_mono_ns(clock, mode, value_ns, now_mono);
    let cpu = current_cpu_index();
    hrtimer_start_on_cpu(cpu, soft_mono, slack_ns, callback, arg, now_mono)
}

/// Non-blocking cancellation attempt (safe from IRQ or process context).
///
/// - Returns `Cancelled` if the timer was still queued and has been removed.
/// - Returns `NotActive` if the timer already completed, was cancelled, or ID is stale.
/// - Returns `Running` if the callback is currently executing on its CPU (and
///   latches `cancel_requested` so a `Restart` return value will NOT re-arm it).
pub fn hrtimer_try_to_cancel(id: HrTimerId) -> HrTimerCancelResult {
    let cpu = id.cpu();
    let slot_idx = id.slot();
    let gen = id.generation();
    if cpu >= cpu_local::MAX_CPUS || slot_idx >= HRTIMERS_PER_CPU || gen == 0 {
        return HrTimerCancelResult::NotActive;
    }

    with_irq_disabled(|| {
        let base = &HRTIMER_BASES[cpu];
        let mut q = base.queue.lock();
        if q.running_id == id.raw() {
            q.running_cancel_requested = true;
            return HrTimerCancelResult::Running;
        }
        let slot = &q.slots[slot_idx];
        if !slot.active || slot.generation != gen {
            return HrTimerCancelResult::NotActive;
        }
        if slot.in_heap {
            if let Some(pos) = slot.heap_pos() {
                if pos < q.heap_len {
                    let _ = q.heap_remove_at(pos);
                }
            }
        }
        let slot_mut = &mut q.slots[slot_idx];
        slot_mut.active = false;
        slot_mut.in_heap = false;
        slot_mut.clear_heap_pos();
        slot_mut.callback = None;
        slot_mut.arg = 0;
        q.cancelled = q.cancelled.saturating_add(1);
        let new_next = q.compute_next_hard_expiry_ns();
        base.store_next_expiry_ns(new_next, Ordering::Release);
        HrTimerCancelResult::Cancelled
    })
}

/// Synchronously cancel an hrtimer from non-IRQ context, spinning if its
/// callback is currently executing on another CPU until the callback finishes.
///
/// Returns `true` if the timer was cancelled before firing, `false` if it had
/// already expired (or was running its final callback / inactive).
pub fn hrtimer_cancel(id: HrTimerId) -> bool {
    loop {
        match hrtimer_try_to_cancel(id) {
            HrTimerCancelResult::Cancelled => return true,
            HrTimerCancelResult::NotActive => return false,
            HrTimerCancelResult::Running => {
                core::hint::spin_loop();
            }
        }
    }
}

/// Reprogram the local CPU's hardware one-shot timer if an active hrtimer is
/// queued on `cpu`. Called from `reschedule_ipi_handler` (for remotely armed
/// timers) and `wait_kick` after exiting tickless `NO_HZ_IDLE`.
#[inline]
pub fn reprogram_local_cpu(cpu: usize, now_mono_ns: u64) -> bool {
    if cpu >= cpu_local::MAX_CPUS {
        return false;
    }
    let next = HRTIMER_BASES[cpu].load_next_expiry_ns(Ordering::Acquire);
    if next == u64::MAX {
        return false;
    }
    let delta_ns = next.saturating_sub(now_mono_ns);
    with_irq_disabled(|| {
        if let Some(hooks) = ARCH_HOOKS.get() {
            (hooks.program_oneshot_ns)(cpu, delta_ns)
        } else {
            false
        }
    })
}

/// Returns `true` iff `id` is currently queued and active on its owning CPU.
pub fn hrtimer_is_active(id: HrTimerId) -> bool {
    let cpu = id.cpu();
    let slot_idx = id.slot();
    let gen = id.generation();
    if cpu >= cpu_local::MAX_CPUS || slot_idx >= HRTIMERS_PER_CPU || gen == 0 {
        return false;
    }
    with_irq_disabled(|| {
        let base = &HRTIMER_BASES[cpu];
        let q = base.queue.lock();
        let slot = &q.slots[slot_idx];
        slot.active && slot.in_heap && slot.generation == gen
    })
}

/// Process all expired hrtimers on `cpu` whose `soft_expires_ns <= now_mono_ns`.
///
/// Invoked from the timer hard-IRQ handler (`timer_hardirq_body`) BEFORE
/// re-arming the LAPIC TSC-deadline timer. Executes callbacks strictly OUTSIDE
/// the per-CPU base lock so callbacks may re-arm or cancel timers cleanly.
///
/// Returns `Some(next_hard_expiry_ns)` as an absolute monotonic nanosecond
/// timestamp for the earliest remaining hard deadline on `cpu` (or `None` if
/// no hrtimers remain queued on `cpu`), so the caller can subtract a fresh
/// post-callback `monotonic_ns()` sample before programming hardware.
pub fn hrtimer_interrupt(cpu: usize, now_mono_ns: u64) -> Option<u64> {
    if cpu >= cpu_local::MAX_CPUS {
        return None;
    }
    let base = &HRTIMER_BASES[cpu];

    // Fast path: lock-free empty check (`u64::MAX`) avoids taking the per-CPU
    // mutex on the common idle 1000 Hz tick when no hrtimers are armed.
    if base.load_next_expiry_ns(Ordering::Acquire) == u64::MAX {
        return None;
    }

    let mut fired_in_pass = 0usize;
    // Cap per-IRQ expirations to bound hard-IRQ latency against misbehaving
    // zero-interval restarting callbacks.
    const MAX_EXPIRATIONS_PER_IRQ: usize = HRTIMERS_PER_CPU * 2;

    for _ in 0..MAX_EXPIRATIONS_PER_IRQ {
        let popped = with_irq_disabled(|| {
            let mut q = base.queue.lock();
            let Some(min_slot) = q.peek_min_slot() else {
                // Preserve any pending N-25 coalesced overflow deadline when the
                // regular timer heap is empty so hardware stays programmed.
                let next_hard = q.compute_next_hard_expiry_ns();
                base.store_next_expiry_ns(next_hard, Ordering::Release);
                return None;
            };
            if q.slots[min_slot].soft_expires_ns > now_mono_ns {
                let next_hard = q.compute_next_hard_expiry_ns();
                base.store_next_expiry_ns(next_hard, Ordering::Release);
                return None;
            }
            let _ = q.heap_remove_at(0);
            let next_after_pop = q.compute_next_hard_expiry_ns();
            base.store_next_expiry_ns(next_after_pop, Ordering::Release);
            let slot = &q.slots[min_slot];
            let gen = slot.generation;
            let cb = slot.callback;
            let arg = slot.arg;
            let slack = slot.slack_ns;
            let id = HrTimerId::pack(cpu, min_slot, gen);
            q.running_id = id.raw();
            q.running_cancel_requested = false;
            q.expired = q.expired.saturating_add(1);
            Some((id, min_slot, gen, cb, arg, slack))
        });

        let Some((id, slot_idx, gen, cb, arg, slack_ns)) = popped else {
            break;
        };

        fired_in_pass += 1;
        let restart = if let Some(func) = cb {
            func(id, cpu, arg)
        } else {
            HrTimerRestart::NoRestart
        };

        with_irq_disabled(|| {
            let mut q = base.queue.lock();
            let cancel_req = q.running_cancel_requested;
            q.running_id = 0;
            q.running_cancel_requested = false;

            if !cancel_req {
                if let HrTimerRestart::Restart {
                    next_soft_expires_ns,
                } = restart
                {
                    let slot = &mut q.slots[slot_idx];
                    if slot.active && slot.generation == gen {
                        slot.soft_expires_ns = next_soft_expires_ns;
                        slot.hard_expires_ns = next_soft_expires_ns
                            .saturating_add(slack_ns)
                            .min(u64::MAX - 1);
                        q.heap_push(slot_idx);
                        q.restarted = q.restarted.saturating_add(1);
                        let next_hard = q.compute_next_hard_expiry_ns();
                        base.store_next_expiry_ns(next_hard, Ordering::Release);
                        return;
                    }
                }
            }

            let slot = &mut q.slots[slot_idx];
            if slot.active && slot.generation == gen {
                slot.active = false;
                slot.in_heap = false;
                slot.clear_heap_pos();
                slot.callback = None;
                slot.arg = 0;
            }
            let next_hard = q.compute_next_hard_expiry_ns();
            base.store_next_expiry_ns(next_hard, Ordering::Release);
        });
    }

    // N-25: Fire coalesced overflow reschedule wakeup if its deadline elapsed.
    let overflow_fired = with_irq_disabled(|| {
        let mut q = base.queue.lock();
        if q.overflow.expire_due(now_mono_ns) {
            let next_hard = q.compute_next_hard_expiry_ns();
            base.store_next_expiry_ns(next_hard, Ordering::Release);
            true
        } else {
            false
        }
    });
    if overflow_fired {
        crate::request_resched_from_irq();
    }

    if fired_in_pass > 1 {
        with_irq_disabled(|| {
            let mut q = base.queue.lock();
            q.coalesced_batch_fires = q.coalesced_batch_fires.saturating_add(1);
        });
    }

    let next_hard = base.load_next_expiry_ns(Ordering::Acquire);
    if next_hard == u64::MAX {
        None
    } else {
        Some(next_hard)
    }
}

/// Arm a reschedule wakeup timer on `target_cpu`. If its slab is full, record
/// the hard deadline in the per-CPU overflow queue and return `Ok(None)`.
pub fn hrtimer_arm_wakeup_on_cpu(
    target_cpu: usize,
    soft_expires_ns: u64,
    slack_ns: u64,
    now_mono_ns: u64,
) -> Result<Option<HrTimerId>, HrTimerError> {
    match hrtimer_start_on_cpu(
        target_cpu,
        soft_expires_ns,
        slack_ns,
        hrtimer_resched_wakeup_cb,
        0,
        now_mono_ns,
    ) {
        Ok(id) => Ok(Some(id)),
        Err(HrTimerError::NoSpace) => {
            if target_cpu >= cpu_local::MAX_CPUS {
                return Err(HrTimerError::InvalidCpu);
            }
            let hard_expires_ns = soft_expires_ns.saturating_add(slack_ns).min(u64::MAX - 1);
            let kick_remote = with_irq_disabled(|| {
                let base = &HRTIMER_BASES[target_cpu];
                let mut q = base.queue.lock();
                let prev_next = base.load_next_expiry_ns(Ordering::Relaxed);
                q.overflow.arm(hard_expires_ns);
                let new_next = q.compute_next_hard_expiry_ns();
                base.store_next_expiry_ns(new_next, Ordering::Release);
                let moved_earlier = new_next < prev_next;
                let local_cpu = current_cpu_index();
                let mut reprogram_delta = None;
                let mut need_remote_kick = false;
                if moved_earlier {
                    if target_cpu == local_cpu {
                        reprogram_delta = Some(new_next.saturating_sub(now_mono_ns));
                        q.reprogram_calls = q.reprogram_calls.saturating_add(1);
                    } else {
                        need_remote_kick = true;
                        q.remote_kicks = q.remote_kicks.saturating_add(1);
                    }
                }
                drop(q);
                // Program local CPU's LAPIC TSC-deadline while local IRQs are
                // still disabled so a racing local timer IRQ cannot observe a
                // stale deadline or migrate this thread to another CPU.
                if let Some(delta_ns) = reprogram_delta {
                    if let Some(hooks) = ARCH_HOOKS.get() {
                        let _ = (hooks.program_oneshot_ns)(target_cpu, delta_ns);
                    }
                }
                need_remote_kick
            });
            if kick_remote {
                if let Some(hooks) = ARCH_HOOKS.get() {
                    (hooks.kick_remote_cpu)(target_cpu);
                }
            }
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// Lock-free hard-IRQ wakeup callback used by `sys_nanosleep` and
/// `sys_clock_nanosleep` to wake a CPU from `hlt` at nanosecond precision.
pub fn hrtimer_resched_wakeup_cb(_id: HrTimerId, _cpu: usize, _arg: u64) -> HrTimerRestart {
    crate::request_resched_from_irq();
    HrTimerRestart::NoRestart
}

/// RAII guard that publishes a task's monotonic nanosecond sleep deadline
/// (`Process::sleep_until_ns`), arms a one-shot nanosecond wakeup hrtimer
/// BEFORE yielding (so even `SCHED_FIFO` tasks yield cleanly and wake on
/// time), and guarantees synchronous cleanup on drop.
pub struct HrTimerSleepGuard {
    pid: Option<crate::process::ProcessId>,
    armed: Option<HrTimerId>,
}

impl HrTimerSleepGuard {
    pub const fn new(pid: Option<crate::process::ProcessId>) -> Self {
        Self { pid, armed: None }
    }

    fn set_sleep_until_ns(&self, deadline_mono_ns: u64) {
        if let Some(pid) = self.pid {
            let is_current = crate::process::current_pid() == Some(pid);
            let now_tick = crate::time::get_ticks();
            let _ = crate::process::with_process_ref(pid, |proc_arc| {
                let mut proc = proc_arc.lock();
                proc.set_sleep_until_ns_locked(deadline_mono_ns, now_tick);
                if deadline_mono_ns == 0
                    && is_current
                    && proc.on_cpu.load(Ordering::Acquire)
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

    /// Publish `sleep_until_ns` (making this task ineligible to the scheduler
    /// until `deadline_mono_ns`) and arm a local one-shot wakeup hrtimer BEFORE
    /// invoking `force_reschedule()`. Returns `true` when an hrtimer (or
    /// coalesced overflow deadline) was armed.
    pub fn arm_before_yield(&mut self, deadline_mono_ns: u64, slack_ns: u64) -> bool {
        self.disarm();
        if !is_highres_active() {
            return false;
        }
        let now_mono = crate::time::monotonic_ns();
        let cpu = current_cpu_index();
        match hrtimer_arm_wakeup_on_cpu(cpu, deadline_mono_ns, slack_ns, now_mono) {
            Ok(id_opt) => {
                self.armed = id_opt;
                self.set_sleep_until_ns(deadline_mono_ns);
                true
            }
            Err(_) => false,
        }
    }

    /// Keep `sleep_until_ns` continuously armed across sleep loop iterations
    /// without flickering `sleep_until_ns` to `0` or cancelling/re-arming an
    /// already-active hrtimer on the current CPU.
    pub fn ensure_armed_before_yield(&mut self, deadline_mono_ns: u64, slack_ns: u64) -> bool {
        if !is_highres_active() {
            return false;
        }
        // Always ensure `sleep_until_ns` is published (e.g. if cleared by a
        // spurious wakeup) without ever zeroing it first.
        if let Some(pid) = self.pid {
            let now_tick = crate::time::get_ticks();
            let _ = crate::process::with_process_ref(pid, |proc_arc| {
                let proc = proc_arc.lock();
                if proc.sleep_until_ns.load(Ordering::Acquire) != deadline_mono_ns {
                    proc.set_sleep_until_ns_locked(deadline_mono_ns, now_tick);
                }
            });
        }
        let cpu = current_cpu_index();
        if let Some(id) = self.armed {
            if id.cpu() == cpu && hrtimer_is_active(id) {
                return true;
            }
            self.armed = None;
            let _ = hrtimer_cancel(id);
        }
        let now_mono = crate::time::monotonic_ns();
        match hrtimer_arm_wakeup_on_cpu(cpu, deadline_mono_ns, slack_ns, now_mono) {
            Ok(id_opt) => {
                self.armed = id_opt;
                true
            }
            Err(_) => {
                self.set_sleep_until_ns(0);
                false
            }
        }
    }

    /// Ensure an active wakeup hrtimer is armed on the CURRENT CPU while local
    /// IRQs are disabled right before `sti; hlt` (handles task migration across
    /// CPUs during `force_reschedule()` or an early firing prior to `hlt`).
    ///
    /// Never spins waiting for a remote running callback under disabled IRQs.
    pub fn ensure_armed_on_current_cpu_irq_disabled(
        &mut self,
        deadline_mono_ns: u64,
        slack_ns: u64,
    ) {
        if !is_highres_active() {
            return;
        }
        let cpu = current_cpu_index();
        if let Some(id) = self.armed {
            if id.cpu() == cpu && hrtimer_is_active(id) {
                return;
            }
            let _ = hrtimer_try_to_cancel(id);
            self.armed = None;
        }
        let now_mono = crate::time::monotonic_ns();
        if let Ok(id_opt) = hrtimer_arm_wakeup_on_cpu(cpu, deadline_mono_ns, slack_ns, now_mono) {
            self.armed = id_opt;
        }
    }

    /// Clear `sleep_until_ns` and synchronously cancel any armed wakeup hrtimer.
    pub fn disarm(&mut self) {
        self.set_sleep_until_ns(0);
        if let Some(id) = self.armed.take() {
            let _ = hrtimer_cancel(id);
        }
    }
}

impl Drop for HrTimerSleepGuard {
    fn drop(&mut self) {
        self.disarm();
    }
}

/// Snapshot hrtimer telemetry for `cpu`.
pub fn cpu_stats(cpu: usize) -> HrTimerStats {
    if cpu >= cpu_local::MAX_CPUS {
        return HrTimerStats::default();
    }
    with_irq_disabled(|| {
        let base = &HRTIMER_BASES[cpu];
        let q = base.queue.lock();
        HrTimerStats {
            active_timers: q.heap_len,
            next_expiry_ns: base.load_next_expiry_ns(Ordering::Acquire),
            started: q.started,
            expired: q.expired,
            cancelled: q.cancelled,
            restarted: q.restarted,
            coalesced_batch_fires: q.coalesced_batch_fires,
            reprogram_calls: q.reprogram_calls,
            remote_kicks: q.remote_kicks,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicUsize;

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static FIRE_ORDER_LEN: AtomicUsize = AtomicUsize::new(0);
    static FIRE_ORDER: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
    static PERIODIC_COUNT: AtomicUsize = AtomicUsize::new(0);
    static CANCEL_IN_CB_TARGET: AtomicU64 = AtomicU64::new(0);
    static CANCEL_IN_CB_RESULT: AtomicUsize = AtomicUsize::new(0);

    fn reset_cpu_base(cpu: usize) {
        let base = &HRTIMER_BASES[cpu];
        let mut q = base.queue.lock();
        *q = HrTimerQueue::new();
        base.store_next_expiry_ns(u64::MAX, Ordering::Release);
    }

    fn record_cb(_id: HrTimerId, _cpu: usize, arg: u64) -> HrTimerRestart {
        // lint-fetch-add: allow (unit test counter)
        let idx = FIRE_ORDER_LEN.fetch_add(1, Ordering::SeqCst);
        if idx < FIRE_ORDER.len() {
            FIRE_ORDER[idx].store(arg, Ordering::SeqCst);
        }
        HrTimerRestart::NoRestart
    }

    fn periodic_cb(_id: HrTimerId, _cpu: usize, step_ns: u64) -> HrTimerRestart {
        // lint-fetch-add: allow (unit test counter)
        let count = PERIODIC_COUNT.fetch_add(1, Ordering::SeqCst) + 1;
        if count < 3 {
            HrTimerRestart::Restart {
                next_soft_expires_ns: (count as u64 + 1) * step_ns,
            }
        } else {
            HrTimerRestart::NoRestart
        }
    }

    fn self_cancelling_periodic_cb(id: HrTimerId, _cpu: usize, _arg: u64) -> HrTimerRestart {
        // Attempting to cancel the currently executing timer from inside its own
        // callback must NOT deadlock (callback runs outside the base lock) and
        // must latch `cancel_requested`, preventing the Restart return from re-arming.
        let res = hrtimer_try_to_cancel(id);
        CANCEL_IN_CB_RESULT.store(
            match res {
                HrTimerCancelResult::Running => 1,
                HrTimerCancelResult::Cancelled => 2,
                HrTimerCancelResult::NotActive => 3,
            },
            Ordering::SeqCst,
        );
        let peer_raw = CANCEL_IN_CB_TARGET.load(Ordering::SeqCst);
        if peer_raw != 0 {
            let _ = hrtimer_try_to_cancel(HrTimerId(peer_raw));
        }
        HrTimerRestart::Restart {
            next_soft_expires_ns: 999_999,
        }
    }

    #[test]
    fn hrtimer_min_heap_ordering_and_range_coalescing() {
        let _guard = TEST_LOCK.lock();
        let cpu = 2;
        reset_cpu_base(cpu);
        FIRE_ORDER_LEN.store(0, Ordering::SeqCst);

        // Arm three timers out of order; timers A and B have overlapping range
        // windows [100_000..=150_000] and [120_000..=200_000] so hardware
        // next_expiry_ns targets 150_000 and coalesces both in one IRQ.
        let id_c = hrtimer_start_on_cpu(cpu, 500_000, 0, record_cb, 3, 0).unwrap();
        let id_b = hrtimer_start_on_cpu(cpu, 120_000, 80_000, record_cb, 2, 0).unwrap();
        let id_a = hrtimer_start_on_cpu(cpu, 100_000, 50_000, record_cb, 1, 0).unwrap();
        assert_ne!(id_a, id_b);
        assert_ne!(id_b, id_c);

        assert_eq!(next_expiry_ns(cpu), 150_000);

        // Firing at 150_000 coalesces both A (soft=100k) and B (soft=120k) in order
        // and returns C's absolute hard expiry (500_000).
        let next_abs = hrtimer_interrupt(cpu, 150_000);
        assert_eq!(next_abs, Some(500_000));
        assert_eq!(FIRE_ORDER_LEN.load(Ordering::SeqCst), 2);
        assert_eq!(FIRE_ORDER[0].load(Ordering::SeqCst), 1);
        assert_eq!(FIRE_ORDER[1].load(Ordering::SeqCst), 2);
        assert_eq!(next_expiry_ns(cpu), 500_000);

        let stats = cpu_stats(cpu);
        assert_eq!(stats.active_timers, 1);
        assert_eq!(stats.coalesced_batch_fires, 1);

        // Firing at 500_000 drains C and leaves the CPU queue empty (u64::MAX).
        assert_eq!(hrtimer_interrupt(cpu, 500_000), None);
        assert_eq!(FIRE_ORDER_LEN.load(Ordering::SeqCst), 3);
        assert_eq!(FIRE_ORDER[2].load(Ordering::SeqCst), 3);
        assert_eq!(next_expiry_ns(cpu), u64::MAX);
    }

    #[test]
    fn hrtimer_cancel_aba_safety_and_periodic_restart() {
        let _guard = TEST_LOCK.lock();
        let cpu = 3;
        reset_cpu_base(cpu);
        PERIODIC_COUNT.store(0, Ordering::SeqCst);

        // Start a periodic timer at 100_000 ns (restarts at 200k and 300k).
        let pid = hrtimer_start_on_cpu(cpu, 100_000, 10_000, periodic_cb, 100_000, 0).unwrap();
        assert_eq!(next_expiry_ns(cpu), 110_000);

        assert_eq!(hrtimer_interrupt(cpu, 100_000), Some(210_000));
        assert_eq!(PERIODIC_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(hrtimer_interrupt(cpu, 200_000), Some(310_000));
        assert_eq!(PERIODIC_COUNT.load(Ordering::SeqCst), 2);
        assert_eq!(hrtimer_interrupt(cpu, 300_000), None);
        assert_eq!(PERIODIC_COUNT.load(Ordering::SeqCst), 3);

        // Reusing the same slot must bump generation so cancelling stale `pid` fails safely.
        let fresh = hrtimer_start_on_cpu(cpu, 400_000, 0, record_cb, 99, 300_000).unwrap();
        assert_eq!(fresh.slot(), pid.slot());
        assert_ne!(fresh.generation(), pid.generation());
        assert_eq!(hrtimer_try_to_cancel(pid), HrTimerCancelResult::NotActive);
        assert_eq!(next_expiry_ns(cpu), 400_000);

        // Cancelling the fresh timer removes it cleanly and resets next_expiry_ns.
        assert!(hrtimer_cancel(fresh));
        assert!(!hrtimer_cancel(fresh));
        assert_eq!(next_expiry_ns(cpu), u64::MAX);
    }

    #[test]
    fn hrtimer_cancel_while_running_blocks_restart_without_deadlock() {
        let _guard = TEST_LOCK.lock();
        let cpu = 4;
        reset_cpu_base(cpu);
        CANCEL_IN_CB_RESULT.store(0, Ordering::SeqCst);

        let peer = hrtimer_start_on_cpu(cpu, 900_000, 0, record_cb, 77, 0).unwrap();
        CANCEL_IN_CB_TARGET.store(peer.raw(), Ordering::SeqCst);
        let _self_id =
            hrtimer_start_on_cpu(cpu, 50_000, 0, self_cancelling_periodic_cb, 0, 0).unwrap();

        // Callback tries to cancel itself (returns Running + latches cancel_requested)
        // AND cancels `peer` while running outside the base lock.
        let next = hrtimer_interrupt(cpu, 50_000);
        assert_eq!(CANCEL_IN_CB_RESULT.load(Ordering::SeqCst), 1);
        assert_eq!(next, None);
        assert_eq!(next_expiry_ns(cpu), u64::MAX);
        assert_eq!(cpu_stats(cpu).active_timers, 0);
    }

    #[test]
    fn hrtimer_slot_exhaustion_fails_closed() {
        let _guard = TEST_LOCK.lock();
        let cpu = 5;
        reset_cpu_base(cpu);

        let mut ids = [HrTimerId(0); HRTIMERS_PER_CPU];
        for (i, slot) in ids.iter_mut().enumerate() {
            *slot = hrtimer_start_on_cpu(
                cpu,
                1_000_000 + (i as u64) * 1_000,
                0,
                record_cb,
                i as u64,
                0,
            )
            .unwrap();
        }
        assert_eq!(
            hrtimer_start_on_cpu(cpu, 500_000, 0, record_cb, 999, 0),
            Err(HrTimerError::NoSpace)
        );
        // Cancel one slot and verify immediate reuse succeeds.
        assert!(hrtimer_cancel(ids[0]));
        let reused = hrtimer_start_on_cpu(cpu, 500_000, 0, record_cb, 999, 0).unwrap();
        assert_eq!(next_expiry_ns(cpu), 500_000);
        assert!(hrtimer_cancel(reused));
        for &id in &ids[1..] {
            assert!(hrtimer_cancel(id));
        }
        assert_eq!(next_expiry_ns(cpu), u64::MAX);
    }

    #[test]
    fn hrtimer_wakeup_overflow_coalesces_earliest_deadline_when_slab_full() {
        use crate::scheduler_hook::{
            irq_resched_pending_for_test, set_irq_resched_pending_for_test,
        };

        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let _guard = TEST_LOCK.lock();
        let previous_resched = irq_resched_pending_for_test();
        let cpu = 6;
        reset_cpu_base(cpu);

        // Fill the slab on this CPU with far-future timers (10s+).
        let mut ids = [HrTimerId(0); HRTIMERS_PER_CPU];
        for (i, slot) in ids.iter_mut().enumerate() {
            *slot = hrtimer_start_on_cpu(
                cpu,
                10_000_000_000 + (i as u64) * 10_000,
                0,
                record_cb,
                i as u64,
                0,
            )
            .unwrap();
        }
        // Regular hrtimer_start_on_cpu fails closed with NoSpace.
        assert_eq!(
            hrtimer_start_on_cpu(cpu, 500_000, 0, record_cb, 999, 0),
            Err(HrTimerError::NoSpace)
        );
        // N-25: A wakeup must reprogram next_expiry_ns even when the slab is full.
        let armed = hrtimer_arm_wakeup_on_cpu(cpu, 500_000, 100_000, 0);
        assert_eq!(armed, Ok(None));
        assert_eq!(next_expiry_ns(cpu), 600_000);
        // An even earlier overflow deadline pulls next_expiry_ns forward.
        let armed2 = hrtimer_arm_wakeup_on_cpu(cpu, 300_000, 50_000, 0);
        assert_eq!(armed2, Ok(None));
        assert_eq!(next_expiry_ns(cpu), 350_000);

        // Duplicate arms coalesce, but the later sleeper still needs its own IRQ.
        assert_eq!(hrtimer_arm_wakeup_on_cpu(cpu, 350_000, 0, 0), Ok(None));
        set_irq_resched_pending_for_test(false);
        assert_eq!(hrtimer_interrupt(cpu, 350_000), Some(600_000));
        assert!(irq_resched_pending_for_test());
        assert_eq!(next_expiry_ns(cpu), 600_000);
        set_irq_resched_pending_for_test(false);
        assert_eq!(hrtimer_interrupt(cpu, 599_999), Some(600_000));
        assert!(!irq_resched_pending_for_test());
        assert_eq!(hrtimer_interrupt(cpu, 600_000), Some(10_000_000_000));
        assert!(irq_resched_pending_for_test());
        assert_eq!(next_expiry_ns(cpu), 10_000_000_000);

        // Regression test (P0-1): an early IRQ when heap is empty MUST preserve
        // a pending future overflow deadline rather than clobbering it to u64::MAX.
        assert_eq!(
            hrtimer_arm_wakeup_on_cpu(cpu, 800_000, 0, 600_000),
            Ok(None)
        );
        for &id in &ids {
            assert!(hrtimer_cancel(id));
        }
        assert_eq!(next_expiry_ns(cpu), 800_000);
        assert_eq!(hrtimer_interrupt(cpu, 700_000), Some(800_000));
        assert_eq!(next_expiry_ns(cpu), 800_000);
        assert_eq!(hrtimer_interrupt(cpu, 800_000), None);
        set_irq_resched_pending_for_test(previous_resched);
        assert_eq!(next_expiry_ns(cpu), u64::MAX);

        // Regression test (P2-13): u64::MAX deadline saturates to u64::MAX - 1
        // so it never collides with the empty sentinel.
        let far_id = hrtimer_start_on_cpu(cpu, u64::MAX, 100, record_cb, 1, 0).unwrap();
        assert_eq!(next_expiry_ns(cpu), u64::MAX - 1);
        assert!(hrtimer_cancel(far_id));
        assert_eq!(next_expiry_ns(cpu), u64::MAX);
    }

    #[test]
    fn hrtimer_overflow_spill_bounds_idle_until_last_deadline() {
        let mut wakeups = OverflowWakeups::new();
        for ns in (1..=OVERFLOW_DEADLINES as u64).rev() {
            wakeups.arm(ns);
            wakeups.arm(ns);
        }
        // An earlier insertion into a full array spills its latest entry.
        wakeups.arm(0);
        let first_spill = OVERFLOW_DEADLINES as u64;
        let last_spill = first_spill + 2 * OVERFLOW_TICK_NS + 1;
        wakeups.arm(last_spill);
        assert_eq!(wakeups.next_ns(), 0);
        assert!(wakeups.expire_due(first_spill - 1));
        assert_eq!(wakeups.next_ns(), first_spill);
        assert!(wakeups.expire_due(first_spill));
        assert_eq!(wakeups.next_ns(), first_spill + OVERFLOW_TICK_NS);
        assert!(wakeups.expire_due(last_spill - 1));
        assert_eq!(wakeups.next_ns(), last_spill);
        assert!(wakeups.expire_due(last_spill));
        assert_eq!(wakeups.next_ns(), u64::MAX);
        assert!(!wakeups.expire_due(u64::MAX));
    }

    #[test]
    fn hrtimer_zero_bss_encoding_roundtrip_and_256_slots() {
        assert_eq!(HRTIMERS_PER_CPU, 256);
        assert_eq!(encode_expiry_raw(u64::MAX), 0);
        assert_eq!(decode_expiry_raw(0), u64::MAX);
        assert_eq!(encode_expiry_raw(0), 1);
        assert_eq!(decode_expiry_raw(1), 0);
        assert_eq!(
            decode_expiry_raw(encode_expiry_raw(123_456_789)),
            123_456_789
        );
        assert_eq!(
            decode_expiry_raw(encode_expiry_raw(u64::MAX - 1)),
            u64::MAX - 1
        );

        // Verify HrTimerCpuBase::new() uses all-zero field values so the 64-CPU
        // static table resides in `.bss` rather than inflating ELF `.data`.
        let empty = HrTimerCpuBase::new();
        assert_eq!(empty.next_expiry_raw.load(Ordering::Relaxed), 0);
        let q = empty.queue.lock();
        assert_eq!(q.overflow.deadlines, [0; OVERFLOW_DEADLINES]);
        assert_eq!(q.overflow.len, 0);
        assert_eq!(q.overflow.spill_next_raw, 0);
        assert_eq!(q.overflow.spill_until_ns, 0);
        assert_eq!(q.heap_len, 0);
        assert_eq!(q.slots[0].heap_pos_plus1, 0);
        assert!(!q.slots[0].active);
        assert!(!q.slots[0].in_heap);
        assert!(q.slots[0].callback.is_none());
    }
}
