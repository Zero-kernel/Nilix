//! Dynamic Kernel & Userspace Probe Registry (`kprobes`/`kretprobes`, `uprobes`/`uretprobes`).
//!
//! Backends `/sys/kernel/tracing/kprobe_events` and `/sys/kernel/tracing/uprobe_events`
//! using bounded fixed-capacity probe tables and lock-free atomic active counters so
//! hot paths incur a single `AtomicUsize::load(Ordering::Relaxed)` when no probes are
//! armed. Probe hits emit structured records into [`crate::ring`] while preserving
//! `kptr` redaction (raw kernel addresses are never exposed in unprivileged listings).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use spin::Mutex;

use crate::counters::{increment_counter, TraceCounter};
use crate::ring::{is_tracing_on, record_tracepoint_with_pid};
use crate::{TraceCategory, TraceId, TraceRecord};

/// Maximum concurrently registered kprobes/kretprobes.
pub const MAX_KPROBES: usize = 64;
const MAX_PROBE_NAME_LEN: usize = 32;
/// Maximum concurrently registered uprobes/uretprobes.
pub const MAX_UPROBES: usize = 64;

/// Probe trigger point kind (entry vs return).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeKind {
    /// Entry probe (`p:`).
    Entry,
    /// Return probe (`r:`).
    Return,
}

impl ProbeKind {
    pub const fn prefix(self) -> char {
        match self {
            Self::Entry => 'p',
            Self::Return => 'r',
        }
    }
}

/// Probe registration error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeError {
    /// Malformed probe specification string.
    InvalidSpec,
    /// Probe with the same name already exists.
    AlreadyExists,
    /// Probe not found.
    NotFound,
    /// Probe table is full.
    TableFull,
    /// A live breakpoint could not be removed. Its registration is still active.
    UnpatchFailed,
}

/// Registered kernel probe (`kprobe` / `kretprobe`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KprobeEntry {
    pub name: String,
    pub symbol: String,
    pub offset: u64,
    pub kind: ProbeKind,
    pub enabled: bool,
    pub hits: u64,
}

/// Registered userspace probe (`uprobe` / `uretprobe`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UprobeEntry {
    pub name: String,
    pub binary_path: String,
    pub offset: u64,
    pub kind: ProbeKind,
    pub enabled: bool,
    pub hits: u64,
}

static ACTIVE_KPROBES: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_UPROBES: AtomicUsize = AtomicUsize::new(0);
static TOTAL_KPROBE_HITS: AtomicU64 = AtomicU64::new(0);
static TOTAL_UPROBE_HITS: AtomicU64 = AtomicU64::new(0);

static KPROBE_TABLE: Mutex<Vec<KprobeEntry>> = Mutex::new(Vec::new());
static UPROBE_TABLE: Mutex<Vec<UprobeEntry>> = Mutex::new(Vec::new());
/// Process-context administrative locks serializing register/unregister/clear
/// across table mutation + live `int3` patch hooks (never acquired in `#BP`
/// `dispatch_*`, which uses `try_lock` on `KPROBE_TABLE`/`UPROBE_TABLE` only; Round-6 P1-1).
// Before patch hooks are installed there is only a table operation. After
// boot the kernel serializes the full transaction with a sleepable guard.
static EARLY_KPROBE_OP_LOCK: Mutex<()> = Mutex::new(());
static UPROBE_OP_LOCK: Mutex<()> = Mutex::new(());

/// Maximum registered kernel symbols resolvable by symbolic kprobes.
pub const MAX_KERNEL_SYMBOLS: usize = 64;

#[derive(Clone, Copy)]
struct KernelSymbolEntry {
    name: &'static str,
    addr: u64,
    size: Option<u64>,
}

static KERNEL_SYMBOLS: Mutex<Vec<KernelSymbolEntry>> = Mutex::new(Vec::new());

/// Optional `int3` text-patching callbacks registered by `kernel_core::probes` at boot.
pub type KprobeInstallHook =
    fn(name: &str, symbol: &str, offset: u64, kind: ProbeKind) -> Result<(), ProbeError>;
pub type KprobeRemoveHook = fn(name: &str) -> Result<(), ProbeError>;
pub type UprobeInstallHook =
    fn(name: &str, binary_path: &str, offset: u64, kind: ProbeKind) -> Result<(), ProbeError>;
pub type UprobeRemoveHook = fn(name: &str);

pub type KprobeOpHook = fn(&mut dyn FnMut() -> Result<(), ProbeError>) -> Result<(), ProbeError>;

static KPROBE_PATCH_HOOKS: spin::Once<(KprobeInstallHook, KprobeRemoveHook, KprobeOpHook)> =
    spin::Once::new();
static UPROBE_PATCH_HOOKS: spin::Once<(UprobeInstallHook, UprobeRemoveHook)> = spin::Once::new();

/// Register boot-time `int3` patching hooks for `kprobe_events`.
pub fn set_kprobe_patch_hooks(
    install: KprobeInstallHook,
    remove: KprobeRemoveHook,
    serialize: KprobeOpHook,
) {
    let _early = EARLY_KPROBE_OP_LOCK.lock();
    KPROBE_PATCH_HOOKS.call_once(|| (install, remove, serialize));
}

/// Serialize table updates with patching, including a possibly sleeping
/// single-step drain. Registration takes the same early lock at boot.
fn kprobe_op(mut op: impl FnMut() -> Result<(), ProbeError>) -> Result<(), ProbeError> {
    if let Some(&(_, _, serialize)) = KPROBE_PATCH_HOOKS.get() {
        return serialize(&mut op);
    }
    let early = EARLY_KPROBE_OP_LOCK.lock();
    if let Some(&(_, _, serialize)) = KPROBE_PATCH_HOOKS.get() {
        drop(early);
        return serialize(&mut op);
    }
    op()
}

/// Register boot-time `int3` patching hooks for `uprobe_events`.
pub fn set_uprobe_patch_hooks(install: UprobeInstallHook, remove: UprobeRemoveHook) {
    UPROBE_PATCH_HOOKS.call_once(|| (install, remove));
}

/// Register a kernel `.text` symbol for symbolic kprobe resolution.
pub fn register_kernel_symbol(name: &'static str, addr: u64) {
    register_kernel_symbol_with_size(name, addr, None);
}

/// Register a kernel `.text` symbol with an optional known byte size upper
/// bound so kprobe instruction-boundary walks never cross into adjacent code.
pub fn register_kernel_symbol_with_size(name: &'static str, addr: u64, size: Option<u64>) {
    if name.is_empty() || addr == 0 || matches!(size, Some(0)) {
        return;
    }
    let mut syms = KERNEL_SYMBOLS.lock();
    if let Some(existing) = syms.iter_mut().find(|s| s.name == name) {
        existing.addr = addr;
        existing.size = size;
        return;
    }
    if syms.len() < MAX_KERNEL_SYMBOLS {
        syms.push(KernelSymbolEntry { name, addr, size });
    }
}

/// Resolve a kernel symbol name to its runtime PIE-relocated virtual address.
pub fn resolve_kernel_symbol(name: &str) -> Option<u64> {
    let syms = KERNEL_SYMBOLS.lock();
    syms.iter().find(|s| s.name == name).map(|s| s.addr)
}

/// Resolve `(base_addr, max_exclusive_offset)` for a registered kernel symbol,
/// tightening the walk limit by both any explicit registered `size` and the
/// distance to the next higher registered symbol address.
pub fn resolve_kernel_symbol_bounds(name: &str) -> Option<(u64, Option<u64>)> {
    let syms = KERNEL_SYMBOLS.lock();
    let entry = syms.iter().find(|s| s.name == name)?;
    let base = entry.addr;
    let mut bound = entry.size;
    for other in syms.iter() {
        if other.addr > base {
            let gap = other.addr - base;
            bound = Some(match bound {
                Some(cur) => cur.min(gap),
                None => gap,
            });
        }
    }
    Some((base, bound))
}

/// Resolve a kprobe `(symbol, offset)` pair into a runtime virtual address.
///
/// Only registered kernel symbol names are accepted so callers can verify
/// instruction boundaries from the function entry; raw `0x...` hex addresses
/// are rejected fail-closed (#441 `kc-ebpf-probes-kexec-8`).
pub fn resolve_kprobe_target_addr(symbol: &str, offset: u64) -> Option<u64> {
    if symbol.is_empty() || symbol.starts_with("0x") || symbol.starts_with("0X") {
        return None;
    }
    let base = resolve_kernel_symbol(symbol)?;
    base.checked_add(offset)
}

#[inline]
fn is_valid_probe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_PROBE_NAME_LEN
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'/')
}

fn parse_u64_auto(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u64>().ok()
    }
}

/// Fast-path check: returns `true` only when at least one kprobe is active.
#[inline]
pub fn has_active_kprobes() -> bool {
    ACTIVE_KPROBES.load(Ordering::Relaxed) != 0
}

/// Fast-path check: returns `true` only when at least one uprobe is active.
#[inline]
pub fn has_active_uprobes() -> bool {
    ACTIVE_UPROBES.load(Ordering::Relaxed) != 0
}

/// Register a `kprobe` or `kretprobe`.
pub fn register_kprobe(
    name: &str,
    symbol: &str,
    offset: u64,
    kind: ProbeKind,
) -> Result<(), ProbeError> {
    if crate::ensure_metrics_read_allowed().is_err() {
        return Err(ProbeError::InvalidSpec);
    }
    if !is_valid_probe_name(name) || symbol.is_empty() || symbol.len() > 64 {
        return Err(ProbeError::InvalidSpec);
    }
    kprobe_op(|| register_kprobe_serialized(name, symbol, offset, kind))
}

fn register_kprobe_serialized(
    name: &str,
    symbol: &str,
    offset: u64,
    kind: ProbeKind,
) -> Result<(), ProbeError> {
    {
        let mut table = KPROBE_TABLE.lock();
        if table.iter().any(|p| p.name == name) {
            return Err(ProbeError::AlreadyExists);
        }
        if table.len() >= MAX_KPROBES {
            return Err(ProbeError::TableFull);
        }
        table.push(KprobeEntry {
            name: String::from(name),
            symbol: String::from(symbol),
            offset,
            kind,
            enabled: true,
            hits: 0,
        });
        ACTIVE_KPROBES.store(
            table.iter().filter(|p| p.enabled).count(),
            Ordering::Release,
        );
    }
    if let Some(&(install, _, _)) = KPROBE_PATCH_HOOKS.get() {
        if let Err(err) = install(name, symbol, offset, kind) {
            // Roll back table entry when live `int3` installation failed so no
            // phantom unpatched kprobe remains in `kprobe_events` (P2-1).
            let mut table = KPROBE_TABLE.lock();
            if let Some(pos) = table.iter().position(|p| p.name == name) {
                table.remove(pos);
                ACTIVE_KPROBES.store(
                    table.iter().filter(|p| p.enabled).count(),
                    Ordering::Release,
                );
            }
            return Err(err);
        }
    }
    Ok(())
}

/// Unregister a kprobe by name.
///
/// Removes the live `INT3` patch BEFORE deleting the table entry so peer CPUs
/// hitting a live breakpoint never observe `ACTIVE_KPROBES == 0` / missing entry.
pub fn unregister_kprobe(name: &str) -> Result<(), ProbeError> {
    if crate::ensure_metrics_read_allowed().is_err() {
        return Err(ProbeError::InvalidSpec);
    }
    kprobe_op(|| {
        let pos = KPROBE_TABLE
            .lock()
            .iter()
            .position(|p| p.name == name)
            .ok_or(ProbeError::NotFound)?;
        remove_kprobe_at(pos)
    })
}

/// The caller holds the administrative guard, so indices stay stable while
/// the live unpatch drains handlers without holding the dispatch table lock.
fn remove_kprobe_at(pos: usize) -> Result<(), ProbeError> {
    if let Some(&(_, remove, _)) = KPROBE_PATCH_HOOKS.get() {
        let mut buf = [0; MAX_PROBE_NAME_LEN];
        let len = {
            let table = KPROBE_TABLE.lock();
            let name = table[pos].name.as_bytes();
            buf[..name.len()].copy_from_slice(name);
            name.len()
        };
        remove(core::str::from_utf8(&buf[..len]).map_err(|_| ProbeError::InvalidSpec)?)?;
    }
    let mut table = KPROBE_TABLE.lock();
    table.remove(pos);
    ACTIVE_KPROBES.store(
        table.iter().filter(|p| p.enabled).count(),
        Ordering::Release,
    );
    Ok(())
}

/// Clear all registered kprobes (e.g., `O_TRUNC` on `kprobe_events`).
///
/// Attempt every unpatch, retaining failed entries for retry and reporting the first error.
pub fn clear_kprobes() -> Result<(), ProbeError> {
    if crate::ensure_metrics_read_allowed().is_err() {
        return Err(ProbeError::InvalidSpec);
    }
    kprobe_op(|| {
        let len = KPROBE_TABLE.lock().len();
        let mut result = Ok(());
        // Removing in reverse keeps every remaining index valid, even on partial failure.
        for pos in (0..len).rev() {
            result = result.and(remove_kprobe_at(pos));
        }
        result
    })
}

/// Parse and apply a Linux `kprobe_events` control line:
/// - `p[:NAME] SYMBOL[+OFFSET]`
/// - `r[:NAME] SYMBOL`
/// - `-:NAME`
pub fn apply_kprobe_event_line(line: &str) -> Result<(), ProbeError> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return Ok(());
    }
    if let Some(rest) = line.strip_prefix("-:") {
        let name = rest
            .split_whitespace()
            .next()
            .ok_or(ProbeError::InvalidSpec)?;
        return unregister_kprobe(name);
    }
    let mut parts = line.split_whitespace();
    let head = parts.next().ok_or(ProbeError::InvalidSpec)?;
    let target = parts.next().ok_or(ProbeError::InvalidSpec)?;

    let (kind, explicit_name) = if let Some(rest) = head.strip_prefix("p:") {
        (ProbeKind::Entry, Some(rest))
    } else if head == "p" {
        (ProbeKind::Entry, None)
    } else if let Some(rest) = head.strip_prefix("r:") {
        (ProbeKind::Return, Some(rest))
    } else if head == "r" {
        (ProbeKind::Return, None)
    } else {
        return Err(ProbeError::InvalidSpec);
    };

    let (symbol, offset) = if let Some((sym, off_str)) = target.split_once('+') {
        let off = parse_u64_auto(off_str).ok_or(ProbeError::InvalidSpec)?;
        (sym, off)
    } else {
        (target, 0)
    };
    let name = explicit_name.filter(|n| !n.is_empty()).unwrap_or(symbol);
    register_kprobe(name, symbol, offset, kind)
}

/// Dispatch a kernel probe site if any matching kprobe is armed.
///
/// Zero-lock fast path when no kprobes are registered.
#[inline]
pub fn dispatch_kprobe(symbol: &str, kind: ProbeKind, pid: u64, arg0: u64, arg1: u64) -> usize {
    dispatch_kprobe_at(symbol, None, kind, pid, arg0, arg1)
}

/// Dispatch a kernel probe site at an explicit `(symbol, offset)` when known.
#[inline]
pub fn dispatch_kprobe_at(
    symbol: &str,
    offset: Option<u64>,
    kind: ProbeKind,
    pid: u64,
    arg0: u64,
    arg1: u64,
) -> usize {
    if !has_active_kprobes() {
        return 0;
    }
    dispatch_kprobe_slow(symbol, offset, kind, pid, arg0, arg1)
}

#[cold]
fn dispatch_kprobe_slow(
    symbol: &str,
    offset: Option<u64>,
    kind: ProbeKind,
    pid: u64,
    arg0: u64,
    arg1: u64,
) -> usize {
    let mut matched = 0usize;
    let Some(mut table) = KPROBE_TABLE.try_lock() else {
        increment_counter(TraceCounter::TracepointsDropped, 1);
        return 0;
    };
    for entry in table.iter_mut() {
        if entry.enabled
            && entry.kind == kind
            && entry.symbol == symbol
            && offset.map_or(true, |off| entry.offset == off)
        {
            entry.hits = entry.hits.saturating_add(1);
            TOTAL_KPROBE_HITS.fetch_add(1, Ordering::Relaxed);
            matched += 1;
            if is_tracing_on() {
                let rec = TraceRecord {
                    id: TraceId::new(0x2100),
                    category: TraceCategory::Custom,
                    name: "kprobe",
                    timestamp: 0,
                    cpu: cpu_local::current_cpu_id(),
                    args: [pid, entry.offset, arg0, arg1, entry.hits, 0],
                    arg_count: 5,
                    fields: &["pid", "offset", "arg0", "arg1", "hits"],
                };
                record_tracepoint_with_pid(&entry.name, pid, &rec);
            }
        }
    }
    matched
}

/// Format all registered kprobes in Linux `/sys/kernel/tracing/kprobe_events` syntax.
///
/// Snapshots entries under lock and formats outside `KPROBE_TABLE` so `#BP`
/// `dispatch_kprobe_slow` (`try_lock`) is never starved by formatting allocations.
pub fn format_kprobe_events() -> String {
    if crate::ensure_metrics_read_allowed().is_err() {
        return String::new();
    }
    let snapshot: Vec<KprobeEntry> = { KPROBE_TABLE.lock().clone() };
    let mut out = String::new();
    for p in snapshot.iter() {
        if p.offset > 0 {
            let _ = writeln!(
                out,
                "{}:{} {}+{:#x}",
                p.kind.prefix(),
                p.name,
                p.symbol,
                p.offset
            );
        } else {
            let _ = writeln!(out, "{}:{} {}", p.kind.prefix(), p.name, p.symbol);
        }
    }
    out
}

/// Register a `uprobe` or `uretprobe` attached to `(binary_path, offset)`.
pub fn register_uprobe(
    name: &str,
    binary_path: &str,
    offset: u64,
    kind: ProbeKind,
) -> Result<(), ProbeError> {
    if crate::ensure_metrics_read_allowed().is_err() {
        return Err(ProbeError::InvalidSpec);
    }
    if !is_valid_probe_name(name)
        || binary_path.is_empty()
        || !binary_path.starts_with('/')
        || binary_path.len() > 128
    {
        return Err(ProbeError::InvalidSpec);
    }
    let _op_guard = UPROBE_OP_LOCK.lock();
    {
        let mut table = UPROBE_TABLE.lock();
        if table.iter().any(|p| p.name == name) {
            return Err(ProbeError::AlreadyExists);
        }
        if table.len() >= MAX_UPROBES {
            return Err(ProbeError::TableFull);
        }
        table.push(UprobeEntry {
            name: String::from(name),
            binary_path: String::from(binary_path),
            offset,
            kind,
            enabled: true,
            hits: 0,
        });
        ACTIVE_UPROBES.store(
            table.iter().filter(|p| p.enabled).count(),
            Ordering::Release,
        );
    }
    if let Some(&(install, _)) = UPROBE_PATCH_HOOKS.get() {
        if let Err(err) = install(name, binary_path, offset, kind) {
            // Roll back table entry on failed installation.
            let mut table = UPROBE_TABLE.lock();
            if let Some(pos) = table.iter().position(|p| p.name == name) {
                table.remove(pos);
                ACTIVE_UPROBES.store(
                    table.iter().filter(|p| p.enabled).count(),
                    Ordering::Release,
                );
            }
            return Err(err);
        }
    }
    Ok(())
}

/// Unregister a uprobe by name (removes live patch BEFORE table entry).
pub fn unregister_uprobe(name: &str) -> Result<(), ProbeError> {
    if crate::ensure_metrics_read_allowed().is_err() {
        return Err(ProbeError::InvalidSpec);
    }
    let _op_guard = UPROBE_OP_LOCK.lock();
    {
        let table = UPROBE_TABLE.lock();
        if !table.iter().any(|p| p.name == name) {
            return Err(ProbeError::NotFound);
        }
    }
    if let Some(&(_, remove)) = UPROBE_PATCH_HOOKS.get() {
        remove(name);
    }
    let mut table = UPROBE_TABLE.lock();
    let Some(pos) = table.iter().position(|p| p.name == name) else {
        return Err(ProbeError::NotFound);
    };
    table.remove(pos);
    ACTIVE_UPROBES.store(
        table.iter().filter(|p| p.enabled).count(),
        Ordering::Release,
    );
    Ok(())
}

/// Clear all registered uprobes (removes live patches BEFORE clearing table).
pub fn clear_uprobes() {
    if crate::ensure_metrics_read_allowed().is_err() {
        return;
    }
    let _op_guard = UPROBE_OP_LOCK.lock();
    let names: Vec<String> = {
        let table = UPROBE_TABLE.lock();
        table.iter().map(|p| p.name.clone()).collect()
    };
    if let Some(&(_, remove)) = UPROBE_PATCH_HOOKS.get() {
        for name in &names {
            remove(name);
        }
    }
    let mut table = UPROBE_TABLE.lock();
    table.clear();
    ACTIVE_UPROBES.store(0, Ordering::Release);
}

/// Parse and apply a Linux `uprobe_events` control line:
/// - `p[:NAME] /path/to/bin:0xOFFSET`
/// - `r[:NAME] /path/to/bin:0xOFFSET`
/// - `-:NAME`
pub fn apply_uprobe_event_line(line: &str) -> Result<(), ProbeError> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return Ok(());
    }
    if let Some(rest) = line.strip_prefix("-:") {
        let name = rest
            .split_whitespace()
            .next()
            .ok_or(ProbeError::InvalidSpec)?;
        return unregister_uprobe(name);
    }
    let mut parts = line.split_whitespace();
    let head = parts.next().ok_or(ProbeError::InvalidSpec)?;
    let target = parts.next().ok_or(ProbeError::InvalidSpec)?;

    let (kind, explicit_name) = if let Some(rest) = head.strip_prefix("p:") {
        (ProbeKind::Entry, Some(rest))
    } else if head == "p" {
        (ProbeKind::Entry, None)
    } else if let Some(rest) = head.strip_prefix("r:") {
        (ProbeKind::Return, Some(rest))
    } else if head == "r" {
        (ProbeKind::Return, None)
    } else {
        return Err(ProbeError::InvalidSpec);
    };

    let (path, off_str) = target.rsplit_once(':').ok_or(ProbeError::InvalidSpec)?;
    let offset = parse_u64_auto(off_str).ok_or(ProbeError::InvalidSpec)?;
    let name = explicit_name
        .filter(|n| !n.is_empty())
        .unwrap_or("uprobe_event");
    register_uprobe(name, path, offset, kind)
}

/// Dispatch a userspace probe hit at `(binary_path, offset)`.
#[inline]
pub fn dispatch_uprobe(
    binary_path: &str,
    offset: u64,
    kind: ProbeKind,
    pid: u64,
    ip: u64,
) -> usize {
    if !has_active_uprobes() {
        return 0;
    }
    dispatch_uprobe_slow(binary_path, offset, kind, pid, ip)
}

#[cold]
fn dispatch_uprobe_slow(
    binary_path: &str,
    offset: u64,
    kind: ProbeKind,
    pid: u64,
    ip: u64,
) -> usize {
    let mut matched = 0usize;
    let Some(mut table) = UPROBE_TABLE.try_lock() else {
        increment_counter(TraceCounter::TracepointsDropped, 1);
        return 0;
    };
    for entry in table.iter_mut() {
        if entry.enabled
            && entry.kind == kind
            && entry.binary_path == binary_path
            && entry.offset == offset
        {
            entry.hits = entry.hits.saturating_add(1);
            TOTAL_UPROBE_HITS.fetch_add(1, Ordering::Relaxed);
            matched += 1;
            if is_tracing_on() {
                let rec = TraceRecord {
                    id: TraceId::new(0x2101),
                    category: TraceCategory::Custom,
                    name: "uprobe",
                    timestamp: 0,
                    cpu: cpu_local::current_cpu_id(),
                    args: [pid, offset, ip, entry.hits, 0, 0],
                    arg_count: 4,
                    fields: &["pid", "offset", "ip", "hits"],
                };
                record_tracepoint_with_pid(&entry.name, pid, &rec);
            }
        }
    }
    matched
}

/// Format all registered uprobes in Linux `/sys/kernel/tracing/uprobe_events` syntax.
pub fn format_uprobe_events() -> String {
    if crate::ensure_metrics_read_allowed().is_err() {
        return String::new();
    }
    let snapshot: Vec<UprobeEntry> = { UPROBE_TABLE.lock().clone() };
    let mut out = String::new();
    for p in snapshot.iter() {
        let _ = writeln!(
            out,
            "{}:{} {}:{:#x}",
            p.kind.prefix(),
            p.name,
            p.binary_path,
            p.offset
        );
    }
    out
}

/// Snapshot total kprobe and uprobe hit counters.
pub fn probe_hit_totals() -> (u64, u64) {
    (
        TOTAL_KPROBE_HITS.load(Ordering::Relaxed),
        TOTAL_UPROBE_HITS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::counters::snapshot_counters;
    use crate::ring::{
        clear_trace_ring, set_tracing_on, snapshot_trace_ring, TraceRingEntry, TRACE_RING_TEST_LOCK,
    };

    fn dropped_total() -> u64 {
        let _ = crate::install_read_guard(|| true);
        let want = crate::counters::counter_name(TraceCounter::TracepointsDropped);
        snapshot_counters()
            .expect("read guard enabled")
            .iter()
            .find(|(name, _)| *name == want)
            .map(|(_, total)| total)
            .unwrap_or(0)
    }

    #[test]
    fn probe_table_contention_increments_tracepoints_dropped() {
        let _serial = TRACE_RING_TEST_LOCK.lock();
        let _ = crate::install_read_guard(|| true);
        clear_kprobes().unwrap();
        clear_uprobes();

        register_kprobe("kp_drop", "do_sys_open", 0, ProbeKind::Entry).expect("register kprobe");
        register_uprobe("up_drop", "/bin/test", 0x100, ProbeKind::Entry).expect("register uprobe");

        let before_kp = dropped_total();
        {
            let _held = KPROBE_TABLE.lock();
            assert_eq!(
                dispatch_kprobe("do_sys_open", ProbeKind::Entry, 42, 1, 2),
                0
            );
        }
        assert_eq!(
            dropped_total(),
            before_kp + 1,
            "contended KPROBE_TABLE try_lock must increment TracepointsDropped"
        );

        let before_up = dropped_total();
        {
            let _held = UPROBE_TABLE.lock();
            assert_eq!(
                dispatch_uprobe("/bin/test", 0x100, ProbeKind::Entry, 42, 0x400100),
                0
            );
        }
        assert_eq!(
            dropped_total(),
            before_up + 1,
            "contended UPROBE_TABLE try_lock must increment TracepointsDropped"
        );

        clear_kprobes().unwrap();
        clear_uprobes();
    }

    #[test]
    fn probe_records_carry_nonzero_monotonic_timestamps_and_pid() {
        let _serial = TRACE_RING_TEST_LOCK.lock();
        let _ = crate::install_read_guard(|| true);
        clear_kprobes().unwrap();
        clear_uprobes();
        clear_trace_ring();
        set_tracing_on(true);

        register_kprobe("kp_ts", "vfs_read", 0, ProbeKind::Entry).expect("register kprobe");
        register_uprobe("up_ts", "/bin/app", 0x200, ProbeKind::Entry).expect("register uprobe");

        assert_eq!(
            dispatch_kprobe("vfs_read", ProbeKind::Entry, 1234, 10, 20),
            1
        );
        assert_eq!(
            dispatch_uprobe("/bin/app", 0x200, ProbeKind::Entry, 5678, 0x400200),
            1
        );

        let mut entries = [TraceRingEntry::empty(); 16];
        let count = snapshot_trace_ring(&mut entries);
        let kp = entries[..count]
            .iter()
            .find(|e| e.name_str() == "kp_ts")
            .expect("kprobe entry recorded");
        let up = entries[..count]
            .iter()
            .find(|e| e.name_str() == "up_ts")
            .expect("uprobe entry recorded");
        assert_eq!(kp.pid, 1234);
        assert_eq!(up.pid, 5678);
        assert!(kp.timestamp_ns > 0);
        assert!(up.timestamp_ns >= kp.timestamp_ns);

        set_tracing_on(false);
        clear_kprobes().unwrap();
        clear_uprobes();
    }

    /// Regression test for PR #503: once `set_kprobe_patch_hooks` installs a
    /// `KprobeOpHook`, `kprobe_op` delegates serialization across
    /// `register_kprobe`, `unregister_kprobe`, and `clear_kprobes` without
    /// acquiring or holding `EARLY_KPROBE_OP_LOCK`.
    #[test]
    fn trace_kprobe_op_delegates_serialization_hook_without_holding_early_lock() {
        static HOOK_SERIALIZE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static HOOK_INSTALL_CALLS: AtomicUsize = AtomicUsize::new(0);
        static HOOK_REMOVE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static EARLY_FREE_IN_SERIALIZE: AtomicUsize = AtomicUsize::new(0);
        static EARLY_FREE_IN_INSTALL: AtomicUsize = AtomicUsize::new(0);
        static EARLY_FREE_IN_REMOVE: AtomicUsize = AtomicUsize::new(0);
        static HOOK_OP_LOCK: Mutex<()> = Mutex::new(());

        fn test_serialize(
            op: &mut dyn FnMut() -> Result<(), ProbeError>,
        ) -> Result<(), ProbeError> {
            let _guard = HOOK_OP_LOCK.lock();
            HOOK_SERIALIZE_CALLS.fetch_add(1, Ordering::AcqRel);
            if EARLY_KPROBE_OP_LOCK.try_lock().is_some() {
                EARLY_FREE_IN_SERIALIZE.fetch_add(1, Ordering::AcqRel);
            }
            op()
        }

        fn test_install(
            _name: &str,
            _symbol: &str,
            _offset: u64,
            _kind: ProbeKind,
        ) -> Result<(), ProbeError> {
            HOOK_INSTALL_CALLS.fetch_add(1, Ordering::AcqRel);
            if EARLY_KPROBE_OP_LOCK.try_lock().is_some() {
                EARLY_FREE_IN_INSTALL.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        }

        fn test_remove(_name: &str) -> Result<(), ProbeError> {
            HOOK_REMOVE_CALLS.fetch_add(1, Ordering::AcqRel);
            if EARLY_KPROBE_OP_LOCK.try_lock().is_some() {
                EARLY_FREE_IN_REMOVE.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        }

        let _serial = TRACE_RING_TEST_LOCK.lock();
        let _ = crate::install_read_guard(|| true);
        clear_kprobes();

        set_kprobe_patch_hooks(test_install, test_remove, test_serialize);

        let ser_before = HOOK_SERIALIZE_CALLS.load(Ordering::Acquire);
        let inst_before = HOOK_INSTALL_CALLS.load(Ordering::Acquire);
        let rem_before = HOOK_REMOVE_CALLS.load(Ordering::Acquire);
        let free_ser_before = EARLY_FREE_IN_SERIALIZE.load(Ordering::Acquire);
        let free_inst_before = EARLY_FREE_IN_INSTALL.load(Ordering::Acquire);
        let free_rem_before = EARLY_FREE_IN_REMOVE.load(Ordering::Acquire);

        // 1. With `EARLY_KPROBE_OP_LOCK` unheld, verify `serialize`, `install`,
        //    and `remove` all observe `EARLY_KPROBE_OP_LOCK` unlocked.
        register_kprobe("kp_hook_a", "sys_getpid", 0, ProbeKind::Entry)
            .expect("register kp_hook_a");
        register_kprobe("kp_hook_b", "sys_getuid", 0, ProbeKind::Entry)
            .expect("register kp_hook_b");
        unregister_kprobe("kp_hook_a").expect("unregister kp_hook_a");
        clear_kprobes();

        assert_eq!(
            HOOK_SERIALIZE_CALLS.load(Ordering::Acquire) - ser_before,
            4,
            "register(x2) + unregister + clear must each invoke KprobeOpHook"
        );
        assert_eq!(HOOK_INSTALL_CALLS.load(Ordering::Acquire) - inst_before, 2);
        assert_eq!(HOOK_REMOVE_CALLS.load(Ordering::Acquire) - rem_before, 2);
        assert_eq!(
            EARLY_FREE_IN_SERIALIZE.load(Ordering::Acquire) - free_ser_before,
            4,
            "KprobeOpHook must run without EARLY_KPROBE_OP_LOCK held"
        );
        assert_eq!(
            EARLY_FREE_IN_INSTALL.load(Ordering::Acquire) - free_inst_before,
            2,
            "install hook must run without EARLY_KPROBE_OP_LOCK held"
        );
        assert_eq!(
            EARLY_FREE_IN_REMOVE.load(Ordering::Acquire) - free_rem_before,
            2,
            "remove hook must run without EARLY_KPROBE_OP_LOCK held"
        );

        // 2. Actively hold `EARLY_KPROBE_OP_LOCK` across register/unregister/clear:
        //    proves `kprobe_op` never attempts to lock `EARLY_KPROBE_OP_LOCK`
        //    once `KPROBE_PATCH_HOOKS` is populated (would deadlock otherwise).
        let ser_held_before = HOOK_SERIALIZE_CALLS.load(Ordering::Acquire);
        {
            let _early_held = EARLY_KPROBE_OP_LOCK.lock();
            register_kprobe("kp_hook_c", "sys_getpid", 0, ProbeKind::Entry)
                .expect("register while EARLY_KPROBE_OP_LOCK held");
            unregister_kprobe("kp_hook_c").expect("unregister while EARLY_KPROBE_OP_LOCK held");
            clear_kprobes();
        }
        assert_eq!(
            HOOK_SERIALIZE_CALLS.load(Ordering::Acquire) - ser_held_before,
            3
        );
    }
}
