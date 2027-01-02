//! Zero-allocation trace ring buffer backing `tracefs` (`/sys/kernel/tracing`).
//!
//! # Concurrency Model
//! - Fixed static ring (`TRACE_RING_CAPACITY = 256` slots).
//! - Each slot stores its payload strictly in `[AtomicU64; TRACE_SLOT_WORDS]` guarded by
//!   a per-slot seqlock (`AtomicU64`): odd = writer in progress, even = committed snapshot.
//! - Writers mask local IRQs and use a bounded try-lock through slot commit and ticket
//!   publication. Contended writes drop without leaving a gap in the ticket stream.
//! - Readers load the raw `u64` words atomically, verify `s1 == s2 && (s1 & 1) == 0`, and
//!   only decode typed fields (`bool`, `TraceCategory`) after seqlock validation (zero UB).
//! - Clearing the ring (`clear_trace_ring`) advances `TRACE_CLEAR_FLOOR` atomically in O(1).

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use crate::counters::{increment_counter, TraceCounter};
use crate::{TraceCategory, TraceRecord};

/// Number of entries in the fixed static trace ring buffer (power of two).
pub const TRACE_RING_CAPACITY: usize = 256;
const TRACE_RING_MASK: usize = TRACE_RING_CAPACITY - 1;

/// Maximum event name bytes stored inline per ring entry.
pub const TRACE_EVENT_NAME_MAX: usize = 32;
/// Maximum free-form message bytes stored inline (for `trace_marker`).
pub const TRACE_MARKER_MSG_MAX: usize = 48;

/// Number of `u64` words per atomic slot:
/// `[ticket, timestamp_ns, pid, meta0, msg_len, args[0..4], name[0..4], msg[0..6]]` = 19 words.
const TRACE_SLOT_WORDS: usize = 19;
const MAX_SLOT_WRITE_RETRIES: usize = 64;

/// Actual fixed shared trace ring buffer capacity in KiB (rounded up).
#[inline]
pub const fn ring_capacity_kb() -> u64 {
    let bytes = (TRACE_RING_CAPACITY * TRACE_SLOT_WORDS * core::mem::size_of::<u64>()) as u64;
    bytes.div_ceil(1024)
}

/// Optional lock-free kernel monotonic-ns clock provider registered by tracefs/boot.
static TRACE_CLOCK_PROVIDER: AtomicUsize = AtomicUsize::new(0);
/// Optional lock-free current-PID provider registered by tracefs/boot.
static TRACE_PID_PROVIDER: AtomicUsize = AtomicUsize::new(0);
/// Monotonic floor shared by both the clock provider and the fallback sequence,
/// guaranteeing non-zero non-decreasing nanosecond timestamps even when a clock
/// provider is registered later or transiently returns `0`.
static LAST_TRACE_TS: AtomicU64 = AtomicU64::new(0);
/// Serializes timestamp assignment, slot commit and ticket publication in `push_entry`.
static TRACE_TICKET_LOCK: spin::Mutex<()> = spin::Mutex::new(());

#[cfg(test)]
pub(crate) static TRACE_RING_TEST_LOCK: spin::Mutex<()> = spin::Mutex::new(());

/// Register a lock-free monotonic nanosecond clock callback for trace records.
#[inline]
pub fn register_clock_provider(provider: fn() -> u64) {
    TRACE_CLOCK_PROVIDER.store(provider as usize, Ordering::Release);
}

/// Register a lock-free current-PID callback for tracepoint records.
#[inline]
pub fn register_pid_provider(provider: fn() -> u64) {
    TRACE_PID_PROVIDER.store(provider as usize, Ordering::Release);
}

#[inline]
fn raw_provider_timestamp_ns() -> u64 {
    let raw = TRACE_CLOCK_PROVIDER.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: Pointer was stored by `register_clock_provider(fn() -> u64)`.
        let provider: fn() -> u64 = unsafe { core::mem::transmute(raw) };
        return provider();
    }
    0
}

#[inline]
fn clamp_monotonic_trace_ts(candidate: u64) -> u64 {
    let sample = if candidate != 0 {
        candidate
    } else {
        raw_provider_timestamp_ns()
    };
    let mut out = 1u64;
    let _ = LAST_TRACE_TS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        let next = if sample != 0 {
            sample.max(cur).max(1)
        } else {
            cur.saturating_add(1).max(1)
        };
        out = next;
        Some(next)
    });
    out
}

/// Return a non-zero monotonic timestamp (nanoseconds) for trace records.
#[inline]
pub fn current_trace_timestamp_ns() -> u64 {
    clamp_monotonic_trace_ts(0)
}

/// Return the current task PID if a PID provider is registered, or `0` otherwise.
#[inline]
pub fn current_trace_pid() -> u64 {
    let raw = TRACE_PID_PROVIDER.load(Ordering::Acquire);
    if raw == 0 {
        return 0;
    }
    // SAFETY: Pointer was stored by `register_pid_provider(fn() -> u64)`.
    let provider: fn() -> u64 = unsafe { core::mem::transmute(raw) };
    provider()
}

#[inline]
fn without_local_irqs<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(all(target_os = "none", target_arch = "x86_64"))]
    {
        let rflags: u64;
        // Omit `nomem`: `pushfq`/`pop` touch the stack and omitting `nomem`
        // acts as a compiler memory barrier so slot writes cannot cross `cli`/`sti`.
        unsafe {
            core::arch::asm!(
                "pushfq",
                "pop {0}",
                "cli",
                out(reg) rflags,
                options(preserves_flags),
            );
        }
        let res = f();
        if (rflags & 0x200) != 0 {
            unsafe {
                core::arch::asm!("sti", options(nostack, preserves_flags));
            }
        }
        res
    }
    #[cfg(not(all(target_os = "none", target_arch = "x86_64")))]
    {
        f()
    }
}

/// Built-in tracer identifiers exposed via `/sys/kernel/tracing/current_tracer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TracerKind {
    Nop = 0,
    Function = 1,
    FunctionGraph = 2,
    Kprobe = 3,
    Uprobe = 4,
}

impl TracerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nop => "nop",
            Self::Function => "function",
            Self::FunctionGraph => "function_graph",
            Self::Kprobe => "kprobe",
            Self::Uprobe => "uprobe",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim() {
            "nop" => Some(Self::Nop),
            "function" => Some(Self::Function),
            "function_graph" => Some(Self::FunctionGraph),
            "kprobe" => Some(Self::Kprobe),
            "uprobe" => Some(Self::Uprobe),
            _ => None,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Function,
            2 => Self::FunctionGraph,
            3 => Self::Kprobe,
            4 => Self::Uprobe,
            _ => Self::Nop,
        }
    }
}

fn decode_category(v: u8) -> TraceCategory {
    match v {
        0 => TraceCategory::Sched,
        1 => TraceCategory::Syscall,
        2 => TraceCategory::Memory,
        3 => TraceCategory::Ipc,
        4 => TraceCategory::Net,
        5 => TraceCategory::Watchdog,
        6 => TraceCategory::Storage,
        7 => TraceCategory::Security,
        _ => TraceCategory::Custom,
    }
}

/// Snapshot of a single entry read out of the lock-free trace ring.
#[derive(Clone, Copy)]
pub struct TraceRingEntry {
    pub ticket: u64,
    pub timestamp_ns: u64,
    pub cpu: u32,
    pub pid: u64,
    pub category: TraceCategory,
    pub is_marker: bool,
    pub name: [u8; TRACE_EVENT_NAME_MAX],
    pub name_len: u8,
    pub args: [u64; 4],
    pub arg_count: u8,
    pub msg: [u8; TRACE_MARKER_MSG_MAX],
    pub msg_len: u8,
}

impl TraceRingEntry {
    pub const fn empty() -> Self {
        Self {
            ticket: 0,
            timestamp_ns: 0,
            cpu: 0,
            pid: 0,
            category: TraceCategory::Custom,
            is_marker: false,
            name: [0u8; TRACE_EVENT_NAME_MAX],
            name_len: 0,
            args: [0u64; 4],
            arg_count: 0,
            msg: [0u8; TRACE_MARKER_MSG_MAX],
            msg_len: 0,
        }
    }

    pub fn name_str(&self) -> &str {
        let len = (self.name_len as usize).min(TRACE_EVENT_NAME_MAX);
        core::str::from_utf8(&self.name[..len]).unwrap_or("unknown")
    }

    pub fn msg_str(&self) -> &str {
        let len = (self.msg_len as usize).min(TRACE_MARKER_MSG_MAX);
        core::str::from_utf8(&self.msg[..len]).unwrap_or("")
    }

    fn encode_words(&self) -> [u64; TRACE_SLOT_WORDS] {
        let mut w = [0u64; TRACE_SLOT_WORDS];
        w[0] = self.ticket;
        w[1] = self.timestamp_ns;
        w[2] = self.pid;
        w[3] = (self.cpu as u64)
            | ((self.category as u8 as u64) << 32)
            | ((self.is_marker as u64) << 40)
            | (((self.name_len as usize).min(TRACE_EVENT_NAME_MAX) as u64) << 48)
            | (((self.arg_count as usize).min(4) as u64) << 56);
        w[4] = (self.msg_len as usize).min(TRACE_MARKER_MSG_MAX) as u64;
        w[5] = self.args[0];
        w[6] = self.args[1];
        w[7] = self.args[2];
        w[8] = self.args[3];
        for i in 0..4 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&self.name[i * 8..(i + 1) * 8]);
            w[9 + i] = u64::from_le_bytes(b);
        }
        for i in 0..6 {
            let mut b = [0u8; 8];
            b.copy_from_slice(&self.msg[i * 8..(i + 1) * 8]);
            w[13 + i] = u64::from_le_bytes(b);
        }
        w
    }

    fn decode_words(w: &[u64; TRACE_SLOT_WORDS]) -> Self {
        let meta0 = w[3];
        let cpu = meta0 as u32;
        let category = decode_category((meta0 >> 32) as u8);
        let is_marker = ((meta0 >> 40) & 1) != 0;
        let name_len = ((meta0 >> 48) as u8).min(TRACE_EVENT_NAME_MAX as u8);
        let arg_count = ((meta0 >> 56) as u8).min(4);
        let msg_len = (w[4] as u8).min(TRACE_MARKER_MSG_MAX as u8);
        let mut name = [0u8; TRACE_EVENT_NAME_MAX];
        for i in 0..4 {
            name[i * 8..(i + 1) * 8].copy_from_slice(&w[9 + i].to_le_bytes());
        }
        let mut msg = [0u8; TRACE_MARKER_MSG_MAX];
        for i in 0..6 {
            msg[i * 8..(i + 1) * 8].copy_from_slice(&w[13 + i].to_le_bytes());
        }
        Self {
            ticket: w[0],
            timestamp_ns: w[1],
            cpu,
            pid: w[2],
            category,
            is_marker,
            name,
            name_len,
            args: [w[5], w[6], w[7], w[8]],
            arg_count,
            msg,
            msg_len,
        }
    }
}

struct TraceRingSlot {
    /// Seqlock word: odd = writer active, even = committed.
    seq: AtomicU64,
    /// Atomic payload words (eliminates data-race and torn-enum/bool UB).
    words: [AtomicU64; TRACE_SLOT_WORDS],
}

impl TraceRingSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            words: [const { AtomicU64::new(0) }; TRACE_SLOT_WORDS],
        }
    }

    /// Called with local IRQs masked and TRACE_TICKET_LOCK held. The single
    /// writer owns the slot until both its sequence and the head are published.
    fn write(&self, entry: &TraceRingEntry) -> bool {
        let cur = self.seq.load(Ordering::Relaxed);
        if cur & 1 != 0 {
            return false;
        }
        self.seq.store(cur.wrapping_add(1), Ordering::Relaxed);
        // Pair with the reader's acquire fence so observing a new payload
        // word also makes the odd sequence visible to its second seq load.
        core::sync::atomic::fence(Ordering::Release);
        for (dst, val) in self.words.iter().zip(entry.encode_words()) {
            dst.store(val, Ordering::Relaxed);
        }
        self.seq.store(cur.wrapping_add(2), Ordering::Release);
        true
    }

    fn read(&self) -> Option<TraceRingEntry> {
        let mut raw = [0u64; TRACE_SLOT_WORDS];
        for _ in 0..8 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 == 0 || (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            for (dst, src) in raw.iter_mut().zip(self.words.iter()) {
                *dst = src.load(Ordering::Relaxed);
            }
            core::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return Some(TraceRingEntry::decode_words(&raw));
            }
        }
        None
    }
}

struct TraceRing {
    slots: [TraceRingSlot; TRACE_RING_CAPACITY],
}

impl TraceRing {
    const fn new() -> Self {
        Self {
            slots: [const { TraceRingSlot::new() }; TRACE_RING_CAPACITY],
        }
    }
}

static TRACE_RING: TraceRing = TraceRing::new();
static TRACING_ON: AtomicBool = AtomicBool::new(false);
static CURRENT_TRACER: AtomicU8 = AtomicU8::new(TracerKind::Nop as u8);
/// Exclusive upper bound on committed tickets. Only the serialized writer advances it.
static TRACE_WRITE_TICKET: AtomicU64 = AtomicU64::new(1);
static TRACE_CLEAR_FLOOR: AtomicU64 = AtomicU64::new(1);

/// Optional lock-free hook notifying `perf_event_open(PERF_TYPE_TRACEPOINT)` samplers.
pub type PerfTracepointHook = fn(trace_id: u32, timestamp_ns: u64, cpu: u32);
static PERF_TP_HOOK: AtomicUsize = AtomicUsize::new(0);

/// Register the lock-free `PERF_TYPE_TRACEPOINT` notification hook (called once at boot).
pub fn register_perf_tracepoint_hook(hook: PerfTracepointHook) {
    PERF_TP_HOOK.store(hook as usize, Ordering::Release);
}

#[inline]
pub fn notify_perf_tracepoint(trace_id: u32, timestamp_ns: u64, cpu: u32) {
    let raw = PERF_TP_HOOK.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: `register_perf_tracepoint_hook` only stores valid `PerfTracepointHook` fn pointers.
        let hook: PerfTracepointHook = unsafe { core::mem::transmute(raw) };
        hook(trace_id, timestamp_ns, cpu);
    }
}

/// Returns whether ring-buffer tracing (`/sys/kernel/tracing/tracing_on`) is enabled.
#[inline]
pub fn is_tracing_on() -> bool {
    TRACING_ON.load(Ordering::Acquire)
}

/// Enable or disable ring-buffer tracing (capability-guarded).
#[inline]
pub fn set_tracing_on(on: bool) {
    if crate::ensure_metrics_read_allowed().is_err() {
        return;
    }
    TRACING_ON.store(on, Ordering::Release);
}

/// Return the active tracer kind (`/sys/kernel/tracing/current_tracer`).
#[inline]
pub fn current_tracer() -> TracerKind {
    TracerKind::from_u8(CURRENT_TRACER.load(Ordering::Acquire))
}

/// Select the active tracer kind (capability-guarded).
#[inline]
pub fn set_current_tracer(kind: TracerKind) {
    if crate::ensure_metrics_read_allowed().is_err() {
        return;
    }
    CURRENT_TRACER.store(kind as u8, Ordering::Release);
}

/// Clear all visible trace ring entries in O(1) without locking or mutating slots
/// (capability-guarded).
pub fn clear_trace_ring() {
    if crate::ensure_metrics_read_allowed().is_err() {
        return;
    }
    let head = TRACE_WRITE_TICKET.load(Ordering::Acquire);
    TRACE_CLEAR_FLOOR.fetch_max(head, Ordering::Release);
}

fn push_entry(mut entry: TraceRingEntry) {
    let committed = without_local_irqs(|| {
        for _ in 0..MAX_SLOT_WRITE_RETRIES {
            if let Some(_guard) = TRACE_TICKET_LOCK.try_lock() {
                let ticket = TRACE_WRITE_TICKET.load(Ordering::Relaxed);
                let Some(next) = ticket.checked_add(1) else {
                    return false;
                };
                entry.ticket = ticket;
                entry.timestamp_ns = clamp_monotonic_trace_ts(entry.timestamp_ns);
                let slot = &TRACE_RING.slots[(ticket as usize) & TRACE_RING_MASK];
                if !slot.write(&entry) {
                    return false;
                }
                TRACE_WRITE_TICKET.store(next, Ordering::Release);
                return true;
            }
            core::hint::spin_loop();
        }
        false
    });
    if !committed {
        increment_counter(TraceCounter::TracepointsDropped, 1);
    }
}

/// Record a kernel tracepoint into the trace ring if `tracing_on == 1`,
/// automatically filling `pid` via [`current_trace_pid`] and ensuring a
/// non-zero monotonic timestamp.
pub fn record_tracepoint(name: &str, record: &TraceRecord) {
    record_tracepoint_with_pid(name, current_trace_pid(), record);
}

/// Record a kernel tracepoint with an explicit `pid` into the trace ring if
/// `tracing_on == 1`.
pub fn record_tracepoint_with_pid(name: &str, pid: u64, record: &TraceRecord) {
    if !is_tracing_on() {
        return;
    }
    let mut entry = TraceRingEntry::empty();
    entry.timestamp_ns = record.timestamp;
    entry.cpu = record.cpu as u32;
    entry.pid = pid;
    entry.category = record.category;
    entry.is_marker = false;
    let name_bytes = name.as_bytes();
    let nlen = name_bytes.len().min(TRACE_EVENT_NAME_MAX);
    entry.name[..nlen].copy_from_slice(&name_bytes[..nlen]);
    entry.name_len = nlen as u8;
    let argc = (record.arg_count as usize).min(4);
    entry.args[..argc].copy_from_slice(&record.args[..argc]);
    entry.arg_count = argc as u8;
    push_entry(entry);
}

/// Record a `function_graph` entry event if `tracing_on == 1` and `current_tracer == FunctionGraph`.
pub fn record_funcgraph_entry(pid: u64, timestamp_ns: u64, func_name: &str, depth: u32) {
    if !is_tracing_on() || current_tracer() != TracerKind::FunctionGraph {
        return;
    }
    let mut entry = TraceRingEntry::empty();
    entry.timestamp_ns = timestamp_ns;
    entry.cpu = cpu_local::current_cpu_id() as u32;
    entry.pid = pid;
    entry.category = TraceCategory::Custom;
    entry.is_marker = false;
    let bytes = func_name.as_bytes();
    let nlen = bytes.len().min(TRACE_EVENT_NAME_MAX);
    entry.name[..nlen].copy_from_slice(&bytes[..nlen]);
    entry.name_len = nlen as u8;
    entry.args[0] = depth as u64;
    entry.args[1] = 0; // 0 = entry
    entry.arg_count = 2;
    push_entry(entry);
}

/// Record a `function_graph` exit event with elapsed `duration_ns`.
pub fn record_funcgraph_exit(
    pid: u64,
    timestamp_ns: u64,
    func_name: &str,
    depth: u32,
    duration_ns: u64,
) {
    if !is_tracing_on() || current_tracer() != TracerKind::FunctionGraph {
        return;
    }
    let mut entry = TraceRingEntry::empty();
    entry.timestamp_ns = timestamp_ns;
    entry.cpu = cpu_local::current_cpu_id() as u32;
    entry.pid = pid;
    entry.category = TraceCategory::Custom;
    entry.is_marker = false;
    let bytes = func_name.as_bytes();
    let nlen = bytes.len().min(TRACE_EVENT_NAME_MAX);
    entry.name[..nlen].copy_from_slice(&bytes[..nlen]);
    entry.name_len = nlen as u8;
    entry.args[0] = depth as u64;
    entry.args[1] = 1; // 1 = exit
    entry.args[2] = duration_ns;
    entry.arg_count = 3;
    push_entry(entry);
}

/// Record a userspace `trace_marker` message into the trace ring if `tracing_on == 1`.
pub fn write_trace_marker(pid: u64, timestamp_ns: u64, msg: &[u8]) {
    if !is_tracing_on() {
        return;
    }
    let mut entry = TraceRingEntry::empty();
    entry.timestamp_ns = timestamp_ns;
    entry.cpu = cpu_local::current_cpu_id() as u32;
    entry.pid = pid;
    entry.category = TraceCategory::Custom;
    entry.is_marker = true;
    let marker_name = b"tracing_mark_write";
    entry.name[..marker_name.len()].copy_from_slice(marker_name);
    entry.name_len = marker_name.len() as u8;

    let mut trimmed = msg;
    while trimmed.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
        trimmed = &trimmed[..trimmed.len() - 1];
    }
    let mlen = trimmed.len().min(TRACE_MARKER_MSG_MAX);
    for (dst, &b) in entry.msg[..mlen].iter_mut().zip(&trimmed[..mlen]) {
        *dst = if (0x20..=0x7e).contains(&b) { b } else { b' ' };
    }
    entry.msg_len = mlen as u8;
    push_entry(entry);
}

/// Snapshot the newest visible ring entries in chronological ticket order into `out`.
/// Returns the number of entries written.
pub fn snapshot_trace_ring(out: &mut [TraceRingEntry]) -> usize {
    if crate::ensure_metrics_read_allowed().is_err() || out.is_empty() {
        return 0;
    }
    let floor = TRACE_CLEAR_FLOOR.load(Ordering::Acquire);
    let head = TRACE_WRITE_TICKET.load(Ordering::Acquire);
    if head <= floor {
        return 0;
    }
    let want = out.len().min(TRACE_RING_CAPACITY) as u64;
    let start = floor.max(head.saturating_sub(want));
    let mut count = 0usize;
    for ticket in start..head {
        let slot = &TRACE_RING.slots[(ticket as usize) & TRACE_RING_MASK];
        // A wrap may have started since we sampled the head. Only return a
        // contiguous prefix so trace_pipe never consumes past an unstable slot.
        let Some(entry) = slot.read().filter(|entry| entry.ticket == ticket) else {
            break;
        };
        out[count] = entry;
        count += 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_ticket_publication_waits_for_slot_commit_and_snapshot_stops_at_gap() {
        let _serial = TRACE_RING_TEST_LOCK.lock();
        let _ = crate::install_read_guard(|| true);
        clear_trace_ring();
        let first = TRACE_WRITE_TICKET.load(Ordering::Acquire);
        let slot = &TRACE_RING.slots[first as usize & TRACE_RING_MASK];
        // Simulate an unavailable slot. A failed write must not publish a hole.
        let seq = slot.seq.fetch_or(1, Ordering::AcqRel);
        push_entry(TraceRingEntry::empty());
        slot.seq.store(seq, Ordering::Release);
        assert_eq!(TRACE_WRITE_TICKET.load(Ordering::Acquire), first);

        for pid in 0..TRACE_RING_CAPACITY as u64 + 3 {
            let mut entry = TraceRingEntry::empty();
            entry.pid = pid;
            push_entry(entry);
        }
        let mut buf = [TraceRingEntry::empty(); TRACE_RING_CAPACITY];
        // Model a slot becoming unstable while a snapshot is in progress.
        let busy = &TRACE_RING.slots[(first as usize + 4) & TRACE_RING_MASK];
        let seq = busy.seq.fetch_or(1, Ordering::AcqRel);
        let n = snapshot_trace_ring(&mut buf);
        busy.seq.store(seq, Ordering::Release);
        assert_eq!(n, 1);
        assert_eq!(buf[0].ticket, first + 3);
        assert_eq!(snapshot_trace_ring(&mut buf), TRACE_RING_CAPACITY);
        for (i, entry) in buf.iter().enumerate() {
            assert_eq!(
                (entry.ticket, entry.pid),
                (first + 3 + i as u64, 3 + i as u64)
            );
        }
        clear_trace_ring();
    }

    #[test]
    fn trace_ring_marker_snapshot_and_clear() {
        let _serial = TRACE_RING_TEST_LOCK.lock();
        let _ = crate::install_read_guard(|| true);
        clear_trace_ring();
        set_tracing_on(true);
        write_trace_marker(42, 1_234_567_890, b"hello tracefs\n");
        let mut buf = [TraceRingEntry::empty(); 8];
        let n = snapshot_trace_ring(&mut buf);
        assert!(n >= 1);
        assert_eq!(buf[n - 1].pid, 42);
        assert!(buf[n - 1].is_marker);
        assert_eq!(buf[n - 1].msg_str(), "hello tracefs");

        clear_trace_ring();
        assert_eq!(snapshot_trace_ring(&mut buf), 0);
        set_tracing_on(false);
    }
}
