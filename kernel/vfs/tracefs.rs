//! Linux-compatible `tracefs` pseudo-filesystem (mounted at `/sys/kernel/tracing`).
//!
//! Exposes ftrace-compatible control files backed by `trace::ring` and the static
//! tracepoint registry:
//! - `tracing_on` (0o644): toggle global trace ring recording (`0` / `1`)
//! - `current_tracer` (0o644): select active tracer (`nop` / `function` / `kprobe`)
//! - `available_tracers` (0o444): list supported tracers
//! - `available_events` (0o444): list registered `<category>:<name>` tracepoints
//! - `set_event` (0o644): enable/disable tracepoints (`<cat>:<name>`, `!<cat>:<name>`, `*:*`)
//! - `trace` (0o644): read formatted trace ring buffer; `O_TRUNC` or write clears the ring
//! - `trace_marker` (0o222): inject userspace event marker into the trace ring

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::any::Any;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicU64, Ordering};
use kernel_core::FileDescriptor;
use mm::{arc_charge_bytes, try_reserve_heap, AdmittedString, AdmittedVec, HeapCharge, HeapClass};

use crate::topology::MutationContext;
use crate::traits::{DacMeta, DirectoryParent, FileSystem, Inode, OpenStat, PreparedFileHandle};
use crate::types::{DirEntry, FileMode, FileType, FsError, OpenFlags, SetAttr, Stat, TimeSpec};

/// Linux `TRACEFS_MAGIC` (`0x7472_6163`).
pub const TRACEFS_MAGIC: u64 = 0x7472_6163;

static NEXT_TRACEFS_ID: AtomicU64 = AtomicU64::new(0x0000_0000_000c_0000);

fn alloc_tracefs_id() -> Result<u64, FsError> {
    NEXT_TRACEFS_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .map_err(|_| FsError::NoSpace)
}

fn alloc_trace_inode<T>(build: impl FnOnce(HeapCharge) -> T) -> Result<Arc<T>, FsError> {
    let bytes = arc_charge_bytes::<T>().map_err(|_| FsError::NoMem)?;
    let res = try_reserve_heap(HeapClass::Vfs, bytes).map_err(|_| FsError::NoMem)?;
    let charge = res.commit().map_err(|_| FsError::NoMem)?;
    Arc::try_new(build(charge)).map_err(|_| FsError::NoMem)
}

fn caller_is_root_tracing_admin() -> bool {
    const CAP_PERFMON: u32 = 38;
    kernel_core::process::current_pid()
        .and_then(|pid| {
            kernel_core::process::with_process_ref(pid, |p| {
                let proc = p.lock();
                proc.user_ns.is_root()
                    && proc
                        .try_credentials_read()
                        .map(|c| {
                            c.has_cap(CAP_PERFMON) || c.has_cap(kernel_core::process::CAP_SYS_ADMIN)
                        })
                        .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

const TRACE_INO_EVENTS_DIR: u64 = 100;
const TRACE_INO_EVENTS_ENABLE: u64 = 101;
const TRACE_INO_CATEGORY_BASE: u64 = 110;
const TRACE_INO_CATEGORY_ENABLE_BASE: u64 = 130;
const TRACE_INO_EVENT_BASE: u64 = 1000;

/// Fixed-capacity stack formatter so `trace_pipe` formatting under `pipe_state.lock()`
/// never performs heap allocations.
struct StackWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> StackWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

    fn len(&self) -> usize {
        self.len
    }
}

impl core::fmt::Write for StackWriter<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let avail = self.buf.len().saturating_sub(self.len);
        let n = bytes.len().min(avail);
        self.buf[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        self.len += n;
        Ok(())
    }
}

fn format_trace_entry_line(entry: &trace::ring::TraceRingEntry, dst: &mut [u8; 256]) -> usize {
    let secs = entry.timestamp_ns / 1_000_000_000;
    let usecs = (entry.timestamp_ns % 1_000_000_000) / 1_000;
    let mut w = StackWriter::new(dst);
    if entry.is_marker {
        let _ = writeln!(
            &mut w,
            "            task-{:<5} [{:03}] {:5}.{:06}: {}: {}",
            entry.pid,
            entry.cpu,
            secs,
            usecs,
            entry.name_str(),
            entry.msg_str()
        );
    } else {
        let _ = writeln!(
            &mut w,
            "            task-{:<5} [{:03}] {:5}.{:06}: {}:{} arg0={:#x} arg1={:#x}",
            entry.pid,
            entry.cpu,
            secs,
            usecs,
            category_name(entry.category),
            entry.name_str(),
            entry.args[0],
            entry.args[1]
        );
    }
    w.len()
}

/// Serialized destructive consumer state for `trace_pipe`.
///
/// Tracks the last fully/partially consumed ring ticket and any leftover bytes from
/// a single line when the caller supplied a buffer shorter than that line, preventing
/// data loss or mid-line truncation across short or concurrent reads.
struct TracePipeState {
    cursor: u64,
    pending: [u8; 256],
    pending_off: usize,
    pending_len: usize,
}

impl TracePipeState {
    const fn new() -> Self {
        Self {
            cursor: 0,
            pending: [0u8; 256],
            pending_off: 0,
            pending_len: 0,
        }
    }

    fn read_from_snapshot(
        &mut self,
        entries: &[trace::ring::TraceRingEntry],
        buf: &mut [u8],
    ) -> usize {
        if buf.is_empty() {
            return 0;
        }
        let mut written = 0usize;
        if self.pending_off < self.pending_len {
            let rem = self.pending_len - self.pending_off;
            let n = rem.min(buf.len());
            buf[..n].copy_from_slice(&self.pending[self.pending_off..self.pending_off + n]);
            self.pending_off += n;
            written += n;
            if self.pending_off >= self.pending_len {
                self.pending_off = 0;
                self.pending_len = 0;
            }
            if written == buf.len() {
                return written;
            }
        }

        let mut line = [0u8; 256];
        for (index, entry) in entries.iter().enumerate() {
            if entry.ticket <= self.cursor {
                continue;
            }
            // Only the start of a snapshot may jump over evicted or cleared
            // tickets. Never permanently consume past a hole inside one.
            if index != 0 && self.cursor.checked_add(1) != Some(entry.ticket) {
                break;
            }
            let line_len = format_trace_entry_line(entry, &mut line);
            let avail = buf.len() - written;
            if line_len <= avail {
                buf[written..written + line_len].copy_from_slice(&line[..line_len]);
                written += line_len;
                self.cursor = entry.ticket;
            } else if written == 0 {
                buf[..avail].copy_from_slice(&line[..avail]);
                let rem = line_len - avail;
                self.pending[..rem].copy_from_slice(&line[avail..line_len]);
                self.pending_off = 0;
                self.pending_len = rem;
                self.cursor = entry.ticket;
                return avail;
            } else {
                // Keep entry unconsumed so the next read starts cleanly on a line boundary.
                break;
            }
        }
        written
    }
}

fn map_probe_err(e: trace::probes::ProbeError) -> FsError {
    use trace::probes::ProbeError;
    match e {
        ProbeError::NotFound => FsError::NotFound,
        ProbeError::AlreadyExists => FsError::Exists,
        ProbeError::TableFull => FsError::NoSpace,
        ProbeError::InvalidSpec => FsError::Invalid,
        ProbeError::UnpatchFailed => FsError::Io,
    }
}

fn map_trace_err(e: trace::TraceError) -> FsError {
    match e {
        trace::TraceError::AccessDenied => FsError::PermDenied,
        _ => FsError::NoMem,
    }
}

const ALL_CATEGORIES: [trace::TraceCategory; 9] = [
    trace::TraceCategory::Sched,
    trace::TraceCategory::Syscall,
    trace::TraceCategory::Memory,
    trace::TraceCategory::Ipc,
    trace::TraceCategory::Net,
    trace::TraceCategory::Watchdog,
    trace::TraceCategory::Storage,
    trace::TraceCategory::Security,
    trace::TraceCategory::Custom,
];

fn category_index(cat: trace::TraceCategory) -> u64 {
    match cat {
        trace::TraceCategory::Sched => 0,
        trace::TraceCategory::Syscall => 1,
        trace::TraceCategory::Memory => 2,
        trace::TraceCategory::Ipc => 3,
        trace::TraceCategory::Net => 4,
        trace::TraceCategory::Watchdog => 5,
        trace::TraceCategory::Storage => 6,
        trace::TraceCategory::Security => 7,
        trace::TraceCategory::Custom => 8,
    }
}

fn category_from_name(name: &str) -> Option<trace::TraceCategory> {
    match name {
        "sched" => Some(trace::TraceCategory::Sched),
        "syscall" => Some(trace::TraceCategory::Syscall),
        "memory" => Some(trace::TraceCategory::Memory),
        "ipc" => Some(trace::TraceCategory::Ipc),
        "net" => Some(trace::TraceCategory::Net),
        "watchdog" => Some(trace::TraceCategory::Watchdog),
        "storage" => Some(trace::TraceCategory::Storage),
        "security" => Some(trace::TraceCategory::Security),
        "custom" => Some(trace::TraceCategory::Custom),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraceFileKind {
    TracingOn,
    CurrentTracer,
    AvailableTracers,
    AvailableEvents,
    SetEvent,
    Trace,
    TraceMarker,
    KprobeEvents,
    UprobeEvents,
    BufferSizeKb,
    BufferTotalSizeKb,
    TracePipe,
}

impl TraceFileKind {
    const ALL: &'static [(&'static str, u64, Self)] = &[
        ("available_events", 2, Self::AvailableEvents),
        ("available_tracers", 3, Self::AvailableTracers),
        ("buffer_size_kb", 11, Self::BufferSizeKb),
        ("buffer_total_size_kb", 12, Self::BufferTotalSizeKb),
        ("current_tracer", 4, Self::CurrentTracer),
        ("kprobe_events", 9, Self::KprobeEvents),
        ("set_event", 5, Self::SetEvent),
        ("trace", 6, Self::Trace),
        ("trace_marker", 7, Self::TraceMarker),
        ("trace_pipe", 13, Self::TracePipe),
        ("tracing_on", 8, Self::TracingOn),
        ("uprobe_events", 10, Self::UprobeEvents),
    ];

    fn from_name(name: &str) -> Option<(u64, Self)> {
        Self::ALL
            .iter()
            .find(|&&(n, _, _)| n == name)
            .map(|&(_, ino, k)| (ino, k))
    }

    fn perm(self) -> u16 {
        match self {
            Self::AvailableEvents | Self::AvailableTracers | Self::BufferTotalSizeKb => 0o444,
            Self::TraceMarker => 0o200,
            Self::Trace => 0o600,
            Self::TracePipe => 0o400,
            Self::TracingOn
            | Self::CurrentTracer
            | Self::SetEvent
            | Self::KprobeEvents
            | Self::UprobeEvents
            | Self::BufferSizeKb => 0o644,
        }
    }
}

fn category_name(cat: trace::TraceCategory) -> &'static str {
    match cat {
        trace::TraceCategory::Sched => "sched",
        trace::TraceCategory::Syscall => "syscall",
        trace::TraceCategory::Memory => "memory",
        trace::TraceCategory::Ipc => "ipc",
        trace::TraceCategory::Net => "net",
        trace::TraceCategory::Watchdog => "watchdog",
        trace::TraceCategory::Storage => "storage",
        trace::TraceCategory::Security => "security",
        trace::TraceCategory::Custom => "custom",
    }
}

struct TraceFsRootInode {
    fs_id: u64,
    _heap_charge: HeapCharge,
}

struct TraceFsFileInode {
    fs_id: u64,
    ino: u64,
    kind: TraceFileKind,
    pipe_state: Arc<spin::Mutex<TracePipeState>>,
    _heap_charge: HeapCharge,
}

struct TraceEventsDirInode {
    fs_id: u64,
    _heap_charge: HeapCharge,
}

struct TraceEventsEnableInode {
    fs_id: u64,
    _heap_charge: HeapCharge,
}

struct TraceCategoryDirInode {
    fs_id: u64,
    category: trace::TraceCategory,
    _heap_charge: HeapCharge,
}

struct TraceCategoryEnableInode {
    fs_id: u64,
    category: trace::TraceCategory,
    _heap_charge: HeapCharge,
}

struct TraceEventDirInode {
    fs_id: u64,
    category: trace::TraceCategory,
    tp_id: u32,
    tp_name: &'static str,
    _heap_charge: HeapCharge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraceEventFileKind {
    Enable,
    Id,
    Format,
}

struct TraceEventFileInode {
    fs_id: u64,
    ino: u64,
    tp_id: u32,
    tp_name: &'static str,
    kind: TraceEventFileKind,
    _heap_charge: HeapCharge,
}

impl TraceFsFileInode {
    fn render_content(&self) -> Result<AdmittedString, FsError> {
        let mut out = AdmittedString::new(HeapClass::Vfs);
        match self.kind {
            TraceFileKind::TracingOn => {
                let s = if trace::ring::is_tracing_on() {
                    "1\n"
                } else {
                    "0\n"
                };
                out.try_push_str(s).map_err(|_| FsError::NoMem)?;
            }
            TraceFileKind::CurrentTracer => {
                out.try_push_str(trace::ring::current_tracer().as_str())
                    .map_err(|_| FsError::NoMem)?;
                out.try_push_str("\n").map_err(|_| FsError::NoMem)?;
            }
            TraceFileKind::AvailableTracers => {
                // Report only wired tracer plugins; kprobe/uprobe are event
                // sources configured via `kprobe_events`/`uprobe_events`.
                out.try_push_str("nop\n").map_err(|_| FsError::NoMem)?;
            }
            TraceFileKind::AvailableEvents => {
                let tps = trace::tracepoints().map_err(|e| match e {
                    trace::TraceError::AccessDenied => FsError::PermDenied,
                    _ => FsError::NoMem,
                })?;
                for tp in tps {
                    writeln!(&mut out, "{}:{}", category_name(tp.category), tp.name)
                        .map_err(|_| FsError::NoMem)?;
                }
            }
            TraceFileKind::SetEvent => {
                let tps = trace::tracepoints().map_err(|e| match e {
                    trace::TraceError::AccessDenied => FsError::PermDenied,
                    _ => FsError::NoMem,
                })?;
                for tp in tps {
                    if tp.enabled {
                        writeln!(&mut out, "{}:{}", category_name(tp.category), tp.name)
                            .map_err(|_| FsError::NoMem)?;
                    }
                }
            }
            TraceFileKind::Trace => {
                writeln!(
                    &mut out,
                    "# tracer: {}",
                    trace::ring::current_tracer().as_str()
                )
                .map_err(|_| FsError::NoMem)?;
                writeln!(&mut out, "#           TASK-PID   CPU#   TIMESTAMP  EVENT")
                    .map_err(|_| FsError::NoMem)?;
                let mut entries = AdmittedVec::new(HeapClass::Vfs);
                entries
                    .try_reserve_exact(trace::ring::TRACE_RING_CAPACITY)
                    .map_err(|_| FsError::NoMem)?;
                for _ in 0..trace::ring::TRACE_RING_CAPACITY {
                    entries
                        .try_push(trace::ring::TraceRingEntry::empty())
                        .map_err(|_| FsError::NoMem)?;
                }
                let n = trace::ring::snapshot_trace_ring(entries.as_mut_slice());
                for entry in &entries.as_slice()[..n] {
                    let secs = entry.timestamp_ns / 1_000_000_000;
                    let usecs = (entry.timestamp_ns % 1_000_000_000) / 1_000;
                    if entry.is_marker {
                        writeln!(
                            &mut out,
                            "            task-{:<5} [{:03}] {:5}.{:06}: {}: {}",
                            entry.pid,
                            entry.cpu,
                            secs,
                            usecs,
                            entry.name_str(),
                            entry.msg_str()
                        )
                        .map_err(|_| FsError::NoMem)?;
                    } else {
                        writeln!(
                            &mut out,
                            "            task-{:<5} [{:03}] {:5}.{:06}: {}:{} arg0={:#x} arg1={:#x}",
                            entry.pid,
                            entry.cpu,
                            secs,
                            usecs,
                            category_name(entry.category),
                            entry.name_str(),
                            entry.args[0],
                            entry.args[1]
                        )
                        .map_err(|_| FsError::NoMem)?;
                    }
                }
            }
            TraceFileKind::KprobeEvents => {
                let listing = trace::probes::format_kprobe_events();
                out.try_push_str(&listing).map_err(|_| FsError::NoMem)?;
            }
            TraceFileKind::UprobeEvents => {
                let listing = trace::probes::format_uprobe_events();
                out.try_push_str(&listing).map_err(|_| FsError::NoMem)?;
            }
            TraceFileKind::BufferSizeKb | TraceFileKind::BufferTotalSizeKb => {
                // Report the actual fixed shared trace ring capacity (KiB).
                writeln!(&mut out, "{}", trace::ring::ring_capacity_kb())
                    .map_err(|_| FsError::NoMem)?;
            }
            TraceFileKind::TracePipe | TraceFileKind::TraceMarker => {
                return Err(FsError::PermDenied);
            }
        }
        Ok(out)
    }

    fn apply_set_event(&self, text: &str) -> Result<(), FsError> {
        let trimmed = text.trim();
        let tps = trace::tracepoints().map_err(map_trace_err)?;
        if trimmed.is_empty() {
            for tp in tps {
                let _ = trace::disable_tracepoint(tp.id);
            }
            return Ok(());
        }
        for line in trimmed.lines() {
            let tok = line.trim();
            if tok.is_empty() {
                continue;
            }
            let (disable, pat) = if let Some(rest) = tok.strip_prefix('!') {
                (true, rest.trim())
            } else {
                (false, tok)
            };
            let mut matched = false;
            for tp in &tps {
                let cat = category_name(tp.category);
                let is_match = pat == "*:*"
                    || pat == "*"
                    || pat == tp.name
                    || pat
                        .split_once(':')
                        .map(|(c, n)| (c == "*" || c == cat) && (n == "*" || n == tp.name))
                        .unwrap_or(false);
                if is_match {
                    matched = true;
                    if disable {
                        let _ = trace::disable_tracepoint(tp.id);
                    } else {
                        let _ = trace::enable_tracepoint(tp.id);
                    }
                }
            }
            if !matched {
                return Err(FsError::Invalid);
            }
        }
        Ok(())
    }
}

impl Inode for TraceFsRootInode {
    fn ino(&self) -> u64 {
        1
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        true
    }

    fn is_file(&self) -> bool {
        false
    }

    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: 0o755,
            uid: 0,
            gid: 0,
        })
    }

    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: 1,
            file_type: FileType::Directory,
            dac: self.dac_meta()?,
        })
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: 1,
            mode: FileMode::directory(0o755),
            nlink: 3,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }

    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if let Some(&(name, ino, _)) = TraceFileKind::ALL.get(offset) {
            return Ok(Some((
                offset + 1,
                DirEntry {
                    name: crate::types::try_dirent_name(name)?,
                    ino,
                    file_type: FileType::Regular,
                },
            )));
        }
        if offset == TraceFileKind::ALL.len() {
            return Ok(Some((
                offset + 1,
                DirEntry {
                    name: crate::types::try_dirent_name("events")?,
                    ino: TRACE_INO_EVENTS_DIR,
                    file_type: FileType::Directory,
                },
            )));
        }
        Ok(None)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for TraceFsFileInode {
    fn ino(&self) -> u64 {
        self.ino
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn is_dir(&self) -> bool {
        false
    }

    fn is_file(&self) -> bool {
        true
    }

    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: self.kind.perm(),
            uid: 0,
            gid: 0,
        })
    }

    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: self.ino,
            file_type: FileType::Regular,
            dac: self.dac_meta()?,
        })
    }

    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(self.kind.perm()),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }

    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            if matches!(
                self.kind,
                TraceFileKind::AvailableEvents
                    | TraceFileKind::AvailableTracers
                    | TraceFileKind::BufferTotalSizeKb
                    | TraceFileKind::TracePipe
            ) {
                return Err(FsError::PermDenied);
            }
            if !caller_is_root_tracing_admin() {
                return Err(FsError::PermDenied);
            }
            if self.kind == TraceFileKind::Trace && flags.is_truncate() {
                trace::ring::clear_trace_ring();
            }
        }
        if flags.is_readable() {
            if self.kind == TraceFileKind::TraceMarker {
                return Err(FsError::PermDenied);
            }
            if matches!(self.kind, TraceFileKind::Trace | TraceFileKind::TracePipe)
                && !caller_is_root_tracing_admin()
            {
                return Err(FsError::PermDenied);
            }
            if matches!(
                self.kind,
                TraceFileKind::AvailableEvents | TraceFileKind::SetEvent
            ) {
                trace::check_read_allowed().map_err(map_trace_err)?;
            }
        }
        let seekable = self.kind != TraceFileKind::TracePipe;
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, seekable))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        if matches!(self.kind, TraceFileKind::Trace | TraceFileKind::TracePipe)
            && !caller_is_root_tracing_admin()
        {
            return Err(FsError::PermDenied);
        }
        // `trace_pipe` is a streaming destructive consumer: snapshot full ring capacity
        // outside `pipe_state.lock()`, then copy/stash under the lock with zero allocations.
        if self.kind == TraceFileKind::TracePipe {
            if buf.is_empty() {
                return Ok(0);
            }
            let mut entries = AdmittedVec::new(HeapClass::Vfs);
            entries
                .try_reserve_exact(trace::ring::TRACE_RING_CAPACITY)
                .map_err(|_| FsError::NoMem)?;
            for _ in 0..trace::ring::TRACE_RING_CAPACITY {
                entries
                    .try_push(trace::ring::TraceRingEntry::empty())
                    .map_err(|_| FsError::NoMem)?;
            }
            let n = trace::ring::snapshot_trace_ring(entries.as_mut_slice());
            let written = {
                let mut state = self.pipe_state.lock();
                state.read_from_snapshot(&entries.as_slice()[..n], buf)
            };
            drop(entries);
            return Ok(written);
        }
        let content = self.render_content()?;
        let bytes = content.as_bytes();
        let off = usize::try_from(offset).unwrap_or(usize::MAX);
        if off >= bytes.len() {
            return Ok(0);
        }
        let n = (bytes.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&bytes[off..off + n]);
        Ok(n)
    }

    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        match self.kind {
            TraceFileKind::TracingOn => {
                let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
                match text.trim() {
                    "0" => trace::ring::set_tracing_on(false),
                    "1" => trace::ring::set_tracing_on(true),
                    _ => return Err(FsError::Invalid),
                }
                Ok(data.len())
            }
            TraceFileKind::CurrentTracer => {
                let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
                let kind = trace::ring::TracerKind::from_name(text).ok_or(FsError::Invalid)?;
                match kind {
                    trace::ring::TracerKind::Nop => {
                        trace::ring::set_current_tracer(kind);
                        Ok(data.len())
                    }
                    trace::ring::TracerKind::Function
                    | trace::ring::TracerKind::FunctionGraph
                    | trace::ring::TracerKind::Kprobe
                    | trace::ring::TracerKind::Uprobe => Err(FsError::NotSupported),
                }
            }
            TraceFileKind::SetEvent => {
                let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
                self.apply_set_event(text)?;
                Ok(data.len())
            }
            TraceFileKind::Trace => {
                trace::ring::clear_trace_ring();
                Ok(data.len())
            }
            TraceFileKind::TraceMarker => {
                let pid = kernel_core::process::current_pid().unwrap_or(0) as u64;
                let ts = kernel_core::time::monotonic_ns();
                trace::ring::write_trace_marker(pid, ts, data);
                Ok(data.len())
            }
            TraceFileKind::KprobeEvents => {
                let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
                for line in text.lines() {
                    trace::probes::apply_kprobe_event_line(line).map_err(map_probe_err)?;
                }
                Ok(data.len())
            }
            TraceFileKind::UprobeEvents => {
                let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
                for line in text.lines() {
                    trace::probes::apply_uprobe_event_line(line).map_err(map_probe_err)?;
                }
                Ok(data.len())
            }
            TraceFileKind::BufferSizeKb => {
                let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
                let kb: u64 = text.trim().parse().map_err(|_| FsError::Invalid)?;
                if kb == 0 {
                    return Err(FsError::Invalid);
                }
                if kb != trace::ring::ring_capacity_kb() {
                    return Err(FsError::NotSupported);
                }
                Ok(data.len())
            }
            TraceFileKind::AvailableEvents
            | TraceFileKind::AvailableTracers
            | TraceFileKind::BufferTotalSizeKb
            | TraceFileKind::TracePipe => Err(FsError::PermDenied),
        }
    }

    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        if !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        match self.kind {
            TraceFileKind::Trace => {
                trace::ring::clear_trace_ring();
                Ok(())
            }
            TraceFileKind::KprobeEvents => trace::probes::clear_kprobes().map_err(map_probe_err),
            TraceFileKind::UprobeEvents => {
                trace::probes::clear_uprobes();
                Ok(())
            }
            TraceFileKind::SetEvent => self.apply_set_event(""),
            TraceFileKind::TracingOn
            | TraceFileKind::CurrentTracer
            | TraceFileKind::TraceMarker
            | TraceFileKind::BufferSizeKb => Ok(()),
            TraceFileKind::AvailableEvents
            | TraceFileKind::AvailableTracers
            | TraceFileKind::BufferTotalSizeKb
            | TraceFileKind::TracePipe => Err(FsError::PermDenied),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for TraceEventsDirInode {
    fn ino(&self) -> u64 {
        TRACE_INO_EVENTS_DIR
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_dir(&self) -> bool {
        true
    }
    fn is_file(&self) -> bool {
        false
    }
    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: 0o755,
            uid: 0,
            gid: 0,
        })
    }
    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: TRACE_INO_EVENTS_DIR,
            file_type: FileType::Directory,
            dac: self.dac_meta()?,
        })
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: TRACE_INO_EVENTS_DIR,
            mode: FileMode::directory(0o755),
            nlink: 2 + ALL_CATEGORIES.len() as u32,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if offset == 0 {
            return Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("enable")?,
                    ino: TRACE_INO_EVENTS_ENABLE,
                    file_type: FileType::Regular,
                },
            )));
        }
        let cat_idx = offset - 1;
        let Some(&cat) = ALL_CATEGORIES.get(cat_idx) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(category_name(cat))?,
                ino: TRACE_INO_CATEGORY_BASE + category_index(cat),
                file_type: FileType::Directory,
            },
        )))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for TraceEventsEnableInode {
    fn ino(&self) -> u64 {
        TRACE_INO_EVENTS_ENABLE
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_dir(&self) -> bool {
        false
    }
    fn is_file(&self) -> bool {
        true
    }
    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: 0o644,
            uid: 0,
            gid: 0,
        })
    }
    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: TRACE_INO_EVENTS_ENABLE,
            file_type: FileType::Regular,
            dac: self.dac_meta()?,
        })
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: TRACE_INO_EVENTS_ENABLE,
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        if flags.is_readable() {
            trace::check_read_allowed().map_err(map_trace_err)?;
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let tps = trace::tracepoints().map_err(map_trace_err)?;
        let mut any_on = false;
        let mut any_off = false;
        for tp in &tps {
            if tp.enabled {
                any_on = true;
            } else {
                any_off = true;
            }
        }
        let s: &[u8] = match (any_on, any_off) {
            (true, true) => b"X\n",
            (true, false) => b"1\n",
            _ => b"0\n",
        };
        let off = usize::try_from(offset).unwrap_or(usize::MAX);
        if off >= s.len() {
            return Ok(0);
        }
        let n = (s.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&s[off..off + n]);
        Ok(n)
    }
    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
        let enable = match text.trim() {
            "0" => false,
            "1" => true,
            _ => return Err(FsError::Invalid),
        };
        let tps = trace::tracepoints().map_err(map_trace_err)?;
        for tp in tps {
            if enable {
                let _ = trace::enable_tracepoint(tp.id);
            } else {
                let _ = trace::disable_tracepoint(tp.id);
            }
        }
        Ok(data.len())
    }
    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        if !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for TraceCategoryDirInode {
    fn ino(&self) -> u64 {
        TRACE_INO_CATEGORY_BASE + category_index(self.category)
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_dir(&self) -> bool {
        true
    }
    fn is_file(&self) -> bool {
        false
    }
    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: 0o755,
            uid: 0,
            gid: 0,
        })
    }
    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: self.ino(),
            file_type: FileType::Directory,
            dac: self.dac_meta()?,
        })
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        let subdirs = trace::tracepoints()
            .map(|tps| {
                tps.iter()
                    .filter(|tp| tp.category == self.category)
                    .count()
                    .min(u32::MAX as usize - 2) as u32
            })
            .unwrap_or(0);
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::directory(0o755),
            nlink: 2 + subdirs,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        if flags.is_readable() {
            trace::check_read_allowed().map_err(map_trace_err)?;
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        if offset == 0 {
            trace::check_read_allowed().map_err(map_trace_err)?;
            return Ok(Some((
                1,
                DirEntry {
                    name: crate::types::try_dirent_name("enable")?,
                    ino: TRACE_INO_CATEGORY_ENABLE_BASE + category_index(self.category),
                    file_type: FileType::Regular,
                },
            )));
        }
        let tps = trace::tracepoints().map_err(map_trace_err)?;
        let Some(tp) = tps
            .iter()
            .filter(|tp| tp.category == self.category)
            .nth(offset - 1)
        else {
            return Ok(None);
        };
        let ino = TRACE_INO_EVENT_BASE.saturating_add(u64::from(tp.id.0).saturating_mul(16));
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(tp.name)?,
                ino,
                file_type: FileType::Directory,
            },
        )))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for TraceCategoryEnableInode {
    fn ino(&self) -> u64 {
        TRACE_INO_CATEGORY_ENABLE_BASE + category_index(self.category)
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_dir(&self) -> bool {
        false
    }
    fn is_file(&self) -> bool {
        true
    }
    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: 0o644,
            uid: 0,
            gid: 0,
        })
    }
    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: self.ino(),
            file_type: FileType::Regular,
            dac: self.dac_meta()?,
        })
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::regular(0o644),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() && !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        if flags.is_readable() {
            trace::check_read_allowed().map_err(map_trace_err)?;
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let tps = trace::tracepoints().map_err(map_trace_err)?;
        let mut any_on = false;
        let mut any_off = false;
        for tp in tps.iter().filter(|tp| tp.category == self.category) {
            if tp.enabled {
                any_on = true;
            } else {
                any_off = true;
            }
        }
        let s: &[u8] = match (any_on, any_off) {
            (true, true) => b"X\n",
            (true, false) => b"1\n",
            _ => b"0\n",
        };
        let off = usize::try_from(offset).unwrap_or(usize::MAX);
        if off >= s.len() {
            return Ok(0);
        }
        let n = (s.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&s[off..off + n]);
        Ok(n)
    }
    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
        let enable = match text.trim() {
            "0" => false,
            "1" => true,
            _ => return Err(FsError::Invalid),
        };
        let tps = trace::tracepoints().map_err(map_trace_err)?;
        for tp in tps.iter().filter(|tp| tp.category == self.category) {
            if enable {
                let _ = trace::enable_tracepoint(tp.id);
            } else {
                let _ = trace::disable_tracepoint(tp.id);
            }
        }
        Ok(data.len())
    }
    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        if !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for TraceEventDirInode {
    fn ino(&self) -> u64 {
        TRACE_INO_EVENT_BASE.saturating_add(u64::from(self.tp_id).saturating_mul(16))
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_dir(&self) -> bool {
        true
    }
    fn is_file(&self) -> bool {
        false
    }
    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        Ok(DacMeta {
            perm: 0o755,
            uid: 0,
            gid: 0,
        })
    }
    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: self.ino(),
            file_type: FileType::Directory,
            dac: self.dac_meta()?,
        })
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino(),
            mode: FileMode::directory(0o755),
            nlink: 2,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            return Err(FsError::IsDir);
        }
        if flags.is_readable() {
            trace::check_read_allowed().map_err(map_trace_err)?;
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        trace::check_read_allowed().map_err(map_trace_err)?;
        const FILES: [(&str, u64); 3] = [("enable", 1), ("id", 2), ("format", 3)];
        let Some(&(name, sub)) = FILES.get(offset) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(name)?,
                ino: self.ino().saturating_add(sub),
                file_type: FileType::Regular,
            },
        )))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Inode for TraceEventFileInode {
    fn ino(&self) -> u64 {
        self.ino
    }
    fn fs_id(&self) -> u64 {
        self.fs_id
    }
    fn is_dir(&self) -> bool {
        false
    }
    fn is_file(&self) -> bool {
        true
    }
    fn dac_meta(&self) -> Result<DacMeta, FsError> {
        let perm = match self.kind {
            TraceEventFileKind::Enable => 0o644,
            TraceEventFileKind::Id | TraceEventFileKind::Format => 0o444,
        };
        Ok(DacMeta {
            perm,
            uid: 0,
            gid: 0,
        })
    }
    fn open_stat(&self) -> Result<OpenStat, FsError> {
        Ok(OpenStat {
            dev: self.fs_id,
            ino: self.ino,
            file_type: FileType::Regular,
            dac: self.dac_meta()?,
        })
    }
    fn stat(&self) -> Result<Stat, FsError> {
        let now = TimeSpec::now();
        let perm = self.dac_meta()?.perm;
        Ok(Stat {
            dev: self.fs_id,
            ino: self.ino,
            mode: FileMode::regular(perm),
            nlink: 1,
            uid: 0,
            gid: 0,
            rdev: 0,
            size: 0,
            blksize: 4096,
            blocks: 0,
            atime: now,
            mtime: now,
            ctime: now,
        })
    }
    fn open(
        self: Arc<Self>,
        flags: OpenFlags,
        prepared: PreparedFileHandle,
    ) -> Result<FileDescriptor, FsError> {
        if flags.is_writable() {
            if self.kind != TraceEventFileKind::Enable || !caller_is_root_tracing_admin() {
                return Err(FsError::PermDenied);
            }
        }
        if flags.is_readable() {
            trace::check_read_allowed().map_err(map_trace_err)?;
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        trace::check_read_allowed().map_err(map_trace_err)?;
        let mut out = AdmittedString::new(HeapClass::Vfs);
        match self.kind {
            TraceEventFileKind::Id => {
                writeln!(&mut out, "{}", self.tp_id).map_err(|_| FsError::NoMem)?;
            }
            TraceEventFileKind::Enable => {
                let enabled = trace::lookup_tracepoint(trace::TraceId::new(self.tp_id))
                    .map_or(false, |tp| tp.is_enabled());
                out.try_push_str(if enabled { "1\n" } else { "0\n" })
                    .map_err(|_| FsError::NoMem)?;
            }
            TraceEventFileKind::Format => {
                writeln!(&mut out, "name: {}", self.tp_name).map_err(|_| FsError::NoMem)?;
                writeln!(&mut out, "ID: {}", self.tp_id).map_err(|_| FsError::NoMem)?;
                out.try_push_str(
                    "format:\n\
                     \tfield:unsigned short common_type;\toffset:0;\tsize:2;\tsigned:0;\n\
                     \tfield:unsigned char common_flags;\toffset:2;\tsize:1;\tsigned:0;\n\
                     \tfield:unsigned char common_preempt_count;\toffset:3;\tsize:1;\tsigned:0;\n\
                     \tfield:int common_pid;\toffset:4;\tsize:4;\tsigned:1;\n\
                     \n\
                     \tfield:u64 arg0;\toffset:8;\tsize:8;\tsigned:0;\n\
                     \tfield:u64 arg1;\toffset:16;\tsize:8;\tsigned:0;\n\
                     \tfield:u64 arg2;\toffset:24;\tsize:8;\tsigned:0;\n\
                     \tfield:u64 arg3;\toffset:32;\tsize:8;\tsigned:0;\n\
                     \n\
                     print fmt: \"arg0=0x%llx arg1=0x%llx\", REC->arg0, REC->arg1\n",
                )
                .map_err(|_| FsError::NoMem)?;
            }
        }
        let bytes = out.as_bytes();
        let off = usize::try_from(offset).unwrap_or(usize::MAX);
        if off >= bytes.len() {
            return Ok(0);
        }
        let n = (bytes.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&bytes[off..off + n]);
        Ok(n)
    }
    fn write_at(&self, _offset: u64, data: &[u8]) -> Result<usize, FsError> {
        if self.kind != TraceEventFileKind::Enable || !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
        let id = trace::TraceId::new(self.tp_id);
        match text.trim() {
            "0" => {
                let _ = trace::disable_tracepoint(id);
            }
            "1" => {
                let _ = trace::enable_tracepoint(id);
            }
            _ => return Err(FsError::Invalid),
        }
        Ok(data.len())
    }
    fn truncate(&self, _length: u64) -> Result<(), FsError> {
        if self.kind != TraceEventFileKind::Enable || !caller_is_root_tracing_admin() {
            return Err(FsError::PermDenied);
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Linux `tracefs` filesystem instance mounted at `/sys/kernel/tracing`.
pub struct TraceFs {
    fs_id: u64,
    root: Arc<TraceFsRootInode>,
    pipe_state: Arc<spin::Mutex<TracePipeState>>,
}

impl TraceFs {
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        fn trace_current_pid() -> u64 {
            kernel_core::process::current_pid().unwrap_or(0) as u64
        }
        trace::ring::register_clock_provider(kernel_core::time::monotonic_ns);
        trace::ring::register_pid_provider(trace_current_pid);

        let fs_id = alloc_tracefs_id()?;
        let root = alloc_trace_inode(|charge| TraceFsRootInode {
            fs_id,
            _heap_charge: charge,
        })?;
        let pipe_state =
            Arc::try_new(spin::Mutex::new(TracePipeState::new())).map_err(|_| FsError::NoMem)?;
        Arc::try_new(Self {
            fs_id,
            root,
            pipe_state,
        })
        .map_err(|_| FsError::NoMem)
    }
}

impl FileSystem for TraceFs {
    fn enforces_rlimit_fsize(&self) -> bool {
        false
    }

    fn fs_id(&self) -> u64 {
        self.fs_id
    }

    fn fs_type(&self) -> &'static str {
        "tracefs"
    }

    fn root_inode(&self) -> Arc<dyn Inode> {
        Arc::clone(&self.root) as Arc<dyn Inode>
    }

    fn directory_parent(&self, inode: &Arc<dyn Inode>) -> Result<Option<DirectoryParent>, FsError> {
        if inode.fs_id() != self.fs_id {
            return Err(FsError::Invalid);
        }
        let any = inode.as_any();
        if any.is::<TraceFsRootInode>() {
            return Ok(None);
        }
        if any.is::<TraceEventsDirInode>() {
            return Ok(Some(DirectoryParent {
                inode: Arc::clone(&self.root) as Arc<dyn Inode>,
                name: crate::types::try_dirent_name("events")?,
                attached: true,
            }));
        }
        if let Some(cat_dir) = any.downcast_ref::<TraceCategoryDirInode>() {
            let events_dir = alloc_trace_inode(|charge| TraceEventsDirInode {
                fs_id: self.fs_id,
                _heap_charge: charge,
            })?;
            return Ok(Some(DirectoryParent {
                inode: events_dir as Arc<dyn Inode>,
                name: crate::types::try_dirent_name(category_name(cat_dir.category))?,
                attached: true,
            }));
        }
        if let Some(ev_dir) = any.downcast_ref::<TraceEventDirInode>() {
            let cat_dir = alloc_trace_inode(|charge| TraceCategoryDirInode {
                fs_id: self.fs_id,
                category: ev_dir.category,
                _heap_charge: charge,
            })?;
            return Ok(Some(DirectoryParent {
                inode: cat_dir as Arc<dyn Inode>,
                name: crate::types::try_dirent_name(ev_dir.tp_name)?,
                attached: true,
            }));
        }
        Err(FsError::NotDir)
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if parent.fs_id() != self.fs_id {
            return Err(FsError::Invalid);
        }
        let any = parent.as_any();
        if any.is::<TraceFsRootInode>() {
            if name == "events" {
                let dir = alloc_trace_inode(|charge| TraceEventsDirInode {
                    fs_id: self.fs_id,
                    _heap_charge: charge,
                })?;
                return Ok(dir as Arc<dyn Inode>);
            }
            let (ino, kind) = TraceFileKind::from_name(name).ok_or(FsError::NotFound)?;
            let file = alloc_trace_inode(|charge| TraceFsFileInode {
                fs_id: self.fs_id,
                ino,
                kind,
                pipe_state: Arc::clone(&self.pipe_state),
                _heap_charge: charge,
            })?;
            return Ok(file as Arc<dyn Inode>);
        }
        if any.is::<TraceEventsDirInode>() {
            if name == "enable" {
                let f = alloc_trace_inode(|charge| TraceEventsEnableInode {
                    fs_id: self.fs_id,
                    _heap_charge: charge,
                })?;
                return Ok(f as Arc<dyn Inode>);
            }
            let cat = category_from_name(name).ok_or(FsError::NotFound)?;
            let dir = alloc_trace_inode(|charge| TraceCategoryDirInode {
                fs_id: self.fs_id,
                category: cat,
                _heap_charge: charge,
            })?;
            return Ok(dir as Arc<dyn Inode>);
        }
        if let Some(cat_dir) = any.downcast_ref::<TraceCategoryDirInode>() {
            if name == "enable" {
                let f = alloc_trace_inode(|charge| TraceCategoryEnableInode {
                    fs_id: self.fs_id,
                    category: cat_dir.category,
                    _heap_charge: charge,
                })?;
                return Ok(f as Arc<dyn Inode>);
            }
            let tps = trace::tracepoints().map_err(map_trace_err)?;
            let tp = tps
                .iter()
                .find(|tp| tp.category == cat_dir.category && tp.name == name)
                .ok_or(FsError::NotFound)?;
            let dir = alloc_trace_inode(|charge| TraceEventDirInode {
                fs_id: self.fs_id,
                category: tp.category,
                tp_id: tp.id.0,
                tp_name: tp.name,
                _heap_charge: charge,
            })?;
            return Ok(dir as Arc<dyn Inode>);
        }
        if let Some(ev_dir) = any.downcast_ref::<TraceEventDirInode>() {
            let (sub, kind) = match name {
                "enable" => (1u64, TraceEventFileKind::Enable),
                "id" => (2u64, TraceEventFileKind::Id),
                "format" => (3u64, TraceEventFileKind::Format),
                _ => return Err(FsError::NotFound),
            };
            let file = alloc_trace_inode(|charge| TraceEventFileInode {
                fs_id: self.fs_id,
                ino: ev_dir.ino().saturating_add(sub),
                tp_id: ev_dir.tp_id,
                tp_name: ev_dir.tp_name,
                kind,
                _heap_charge: charge,
            })?;
            return Ok(file as Arc<dyn Inode>);
        }
        Err(FsError::NotDir)
    }

    fn create(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _mode: FileMode,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn unlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _expected_ino: u64,
        _must_be_dir: Option<bool>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn rename(
        &self,
        _old_parent: &Arc<dyn Inode>,
        _old_name: &str,
        _new_parent: &Arc<dyn Inode>,
        _new_name: &str,
        _noreplace: bool,
        _expected_src_ino: u64,
        _expected_dest_ino: Option<u64>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn symlink(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &str,
        _context: &MutationContext<'_>,
    ) -> Result<Arc<dyn Inode>, FsError> {
        Err(FsError::ReadOnly)
    }

    fn link(
        &self,
        _parent: &Arc<dyn Inode>,
        _name: &str,
        _target: &Arc<dyn Inode>,
        _context: &MutationContext<'_>,
    ) -> Result<(), FsError> {
        Err(FsError::ReadOnly)
    }

    fn sync(&self) -> Result<(), FsError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracefs_probes_funcgraph_and_kdump_vmcore_elf64() {
        // Both tracefs tests mutate the same global trace ring.
        let _serial = crate::HEAP_TEST_LOCK.lock();
        let _ = trace::install_read_guard(|| true);
        // 1. Dynamic kprobe/kretprobe + uprobe/uretprobe registration, dispatch, and formatting.
        trace::probes::clear_kprobes().unwrap();
        trace::probes::clear_uprobes();
        trace::ring::clear_trace_ring();
        trace::ring::set_tracing_on(true);
        trace::ring::set_current_tracer(trace::ring::TracerKind::FunctionGraph);

        trace::probes::apply_kprobe_event_line("p:sys_open do_sys_open+0x4").unwrap();
        trace::probes::apply_kprobe_event_line("r:sys_open_ret do_sys_open").unwrap();
        trace::probes::apply_uprobe_event_line("p:main_entry /bin/busybox:0x1040").unwrap();
        assert!(trace::probes::has_active_kprobes());
        assert!(trace::probes::has_active_uprobes());
        assert!(trace::probes::format_kprobe_events().contains("p:sys_open do_sys_open+0x4"));
        assert!(trace::probes::format_uprobe_events().contains("p:main_entry /bin/busybox:0x1040"));

        assert_eq!(
            trace::probes::dispatch_kprobe("do_sys_open", trace::probes::ProbeKind::Entry, 7, 1, 2),
            1
        );
        assert_eq!(
            trace::probes::dispatch_uprobe(
                "/bin/busybox",
                0x1040,
                trace::probes::ProbeKind::Entry,
                7,
                0x401040
            ),
            1
        );
        trace::ring::record_funcgraph_entry(7, 1000, "vfs_open", 1);
        trace::ring::record_funcgraph_exit(7, 1450, "vfs_open", 1, 450);

        let mut ring_buf = [trace::ring::TraceRingEntry::empty(); 16];
        let count = trace::ring::snapshot_trace_ring(&mut ring_buf);
        assert!(count >= 4);
        let kprobe_entry = ring_buf[..count]
            .iter()
            .find(|e| e.name_str() == "sys_open")
            .expect("kprobe record in ring");
        assert_eq!(kprobe_entry.pid, 7);
        assert!(kprobe_entry.timestamp_ns > 0);
        let uprobe_entry = ring_buf[..count]
            .iter()
            .find(|e| e.name_str() == "main_entry")
            .expect("uprobe record in ring");
        assert_eq!(uprobe_entry.pid, 7);
        assert!(uprobe_entry.timestamp_ns >= kprobe_entry.timestamp_ns);

        trace::probes::apply_kprobe_event_line("-:sys_open").unwrap();
        trace::probes::apply_kprobe_event_line("-:sys_open_ret").unwrap();
        trace::probes::apply_uprobe_event_line("-:main_entry").unwrap();
        assert!(!trace::probes::has_active_kprobes());
        assert!(!trace::probes::has_active_uprobes());
        trace::ring::set_tracing_on(false);
        trace::ring::set_current_tracer(trace::ring::TracerKind::Nop);

        // 2. Crashkernel ELF64 vmcore builder + kptr redaction check.
        let payload = [0xABu8; 64];
        let seg = trace::kdump::VmcoreSegment {
            paddr: 0x0010_0000,
            vaddr: 0xffff_ffff_8010_0000,
            data: &payload,
        };
        let regs = trace::kdump::VmcoreRegs {
            rip: 0xffff_ffff_8012_3456,
            rsp: 0xffff_8880_0001_f000,
            rbp: 0xffff_8880_0001_f080,
            cr2: 0xdead_beef,
            cr3: 0x0020_0000,
            rflags: 0x246,
        };
        let vmcore_redacted = trace::kdump::build_vmcore_elf64(regs, 12345, &[seg], true);
        assert_eq!(&vmcore_redacted[0..4], b"\x7fELF");
        assert_eq!(
            u16::from_le_bytes([vmcore_redacted[16], vmcore_redacted[17]]),
            4
        ); // ET_CORE
        assert_eq!(
            u16::from_le_bytes([vmcore_redacted[18], vmcore_redacted[19]]),
            62
        ); // EM_X86_64
           // Verify redacted build does NOT leak raw kernel RIP bytes.
        let rip_le = regs.rip.to_le_bytes();
        assert!(
            !vmcore_redacted.windows(8).any(|w| w == rip_le),
            "redacted vmcore must not leak raw kernel RIP"
        );
        let vmcore_full = trace::kdump::build_vmcore_elf64(regs, 12345, &[seg], false);
        assert!(vmcore_full.windows(8).any(|w| w == rip_le));
        assert!(vmcore_full.windows(10).any(|w| w == b"VMCOREINFO"));
    }

    #[test]
    fn tracefs_events_hierarchy_buffer_size_and_trace_pipe() {
        // TraceFs inode and directory allocations use the shared VFS heap ledger.
        let _serial = crate::HEAP_TEST_LOCK.lock();
        fn allow_trace_reads() -> bool {
            true
        }
        let _ = trace::install_read_guard(allow_trace_reads);
        static TEST_TP: trace::Tracepoint = trace::Tracepoint::new(
            trace::TraceId::new(0x0FF1),
            "sched_test_m6",
            trace::TraceCategory::Sched,
            &["arg0", "arg1"],
        );
        let _ = trace::register_tracepoint(&TEST_TP);

        let fs = TraceFs::try_new().expect("tracefs");
        let root = fs.root_inode();
        let read_str = |inode: &Arc<dyn Inode>| -> alloc::string::String {
            let mut buf = [0u8; 1024];
            let n = inode.read_at(0, &mut buf).expect("read");
            // lint-fallible: BOUNDED(test-only UTF-8 fixture, at most 1024 bytes)
            alloc::string::String::from(core::str::from_utf8(&buf[..n]).expect("utf8"))
        };

        // 1. `buffer_size_kb`, `buffer_total_size_kb`, and `available_tracers`
        let bsz = fs.lookup(&root, "buffer_size_kb").expect("buffer_size_kb");
        let btot = fs
            .lookup(&root, "buffer_total_size_kb")
            .expect("buffer_total_size_kb");
        let avail_tracers = fs
            .lookup(&root, "available_tracers")
            .expect("available_tracers");
        let expected_kb = trace::ring::ring_capacity_kb();
        assert_eq!(read_str(&bsz).trim().parse::<u64>().unwrap(), expected_kb);
        assert_eq!(read_str(&btot).trim().parse::<u64>().unwrap(), expected_kb);
        assert_eq!(btot.write_at(0, b"128\n"), Err(FsError::PermDenied));
        assert_eq!(read_str(&avail_tracers), "nop\n");

        // 2. `events/` -> `sched/` -> `sched_test_m6/` -> `{id, enable, format}`
        let events_dir = fs.lookup(&root, "events").expect("events dir");
        assert!(events_dir.is_dir());
        assert_eq!(
            fs.directory_parent(&events_dir)
                .unwrap()
                .unwrap()
                .name
                .as_str(),
            "events"
        );
        let events_enable = fs.lookup(&events_dir, "enable").expect("events/enable");
        let ev_en_txt = read_str(&events_enable);
        assert!(matches!(ev_en_txt.as_str(), "0\n" | "1\n" | "X\n"));

        let sched_dir = fs.lookup(&events_dir, "sched").expect("events/sched");
        assert!(sched_dir.is_dir());
        assert_eq!(
            fs.directory_parent(&sched_dir)
                .unwrap()
                .unwrap()
                .name
                .as_str(),
            "sched"
        );
        let tp_dir = fs
            .lookup(&sched_dir, "sched_test_m6")
            .expect("events/sched/sched_test_m6");
        assert!(tp_dir.is_dir());
        assert_eq!(
            fs.directory_parent(&tp_dir).unwrap().unwrap().name.as_str(),
            "sched_test_m6"
        );

        let id_f = fs.lookup(&tp_dir, "id").expect("id");
        assert_eq!(read_str(&id_f), "4081\n"); // 0x0FF1
        assert_eq!(id_f.write_at(0, b"1"), Err(FsError::PermDenied));

        let fmt_f = fs.lookup(&tp_dir, "format").expect("format");
        let fmt_txt = read_str(&fmt_f);
        assert!(fmt_txt.contains("name: sched_test_m6\n"));
        assert!(fmt_txt.contains("ID: 4081\n"));
        assert!(fmt_txt.contains("common_pid"));
        assert_eq!(fmt_f.write_at(0, b"x"), Err(FsError::PermDenied));

        let en_f = fs.lookup(&tp_dir, "enable").expect("enable");
        assert_eq!(read_str(&en_f), "0\n");
        // Unprivileged caller (no active root process) must be denied write/trace_pipe read.
        assert_eq!(en_f.write_at(0, b"1\n"), Err(FsError::PermDenied));
        let pipe_f = fs.lookup(&root, "trace_pipe").expect("trace_pipe");
        assert_eq!(pipe_f.read_at(0, &mut [0u8; 64]), Err(FsError::PermDenied));
        assert_eq!(pipe_f.write_at(0, b"x"), Err(FsError::PermDenied));

        // 3. Per-category `events/sched/enable`, directory nlink accuracy, and cross-fs guard.
        assert_eq!(root.stat().unwrap().nlink, 3);
        assert!(sched_dir.stat().unwrap().nlink >= 3);
        let sched_en = fs
            .lookup(&sched_dir, "enable")
            .expect("events/sched/enable");
        let sched_en_txt = read_str(&sched_en);
        assert!(matches!(sched_en_txt.as_str(), "0\n" | "1\n" | "X\n"));
        assert_eq!(sched_en.write_at(0, b"1\n"), Err(FsError::PermDenied));

        let other_fs = TraceFs::try_new().expect("second tracefs");
        let other_root = other_fs.root_inode();
        assert_eq!(
            fs.lookup(&other_root, "events").err(),
            Some(FsError::Invalid)
        );
        assert_eq!(
            fs.directory_parent(&other_root).err(),
            Some(FsError::Invalid)
        );

        // 4. `TracePipeState` lossless streaming: 0-byte reads, short-buffer reads, and line boundaries.
        let mut e1 = trace::ring::TraceRingEntry::empty();
        e1.ticket = 10;
        e1.pid = 42;
        e1.cpu = 1;
        e1.timestamp_ns = 1_000_000_000;
        e1.is_marker = true;
        e1.name[..12].copy_from_slice(b"tracing_mark");
        e1.name_len = 12;
        e1.msg[..5].copy_from_slice(b"hello");
        e1.msg_len = 5;

        let mut e2 = e1;
        e2.ticket = 11;
        e2.msg[..5].copy_from_slice(b"world");

        let mut line1_ref = [0u8; 256];
        let l1_len = format_trace_entry_line(&e1, &mut line1_ref);
        let mut line2_ref = [0u8; 256];
        let l2_len = format_trace_entry_line(&e2, &mut line2_ref);
        let snap = [e1, e2];

        let mut pipe = TracePipeState::new();
        // Zero-length read must not consume or lose entries.
        assert_eq!(pipe.read_from_snapshot(&snap, &mut []), 0);
        // Short buffer smaller than line 1: must return prefix and stash exact remainder.
        let mut short = [0u8; 17];
        assert_eq!(pipe.read_from_snapshot(&snap, &mut short), 17);
        assert_eq!(&short, &line1_ref[..17]);
        // Buffer sized to hold remainder of line 1 + partial line 2: must stop at line 1 boundary!
        let mut mid = [0u8; 256];
        let mid_cap = (l1_len - 17) + (l2_len / 2);
        let n_mid = pipe.read_from_snapshot(&snap, &mut mid[..mid_cap]);
        assert_eq!(n_mid, l1_len - 17);
        assert_eq!(&mid[..n_mid], &line1_ref[17..l1_len]);
        // Next full read delivers line 2 intact, then EOF (0).
        let mut full = [0u8; 256];
        let n_full = pipe.read_from_snapshot(&snap, &mut full);
        assert_eq!(n_full, l2_len);
        assert_eq!(&full[..n_full], &line2_ref[..l2_len]);
        assert_eq!(pipe.read_from_snapshot(&snap, &mut full), 0);

        let mut late = e2;
        late.ticket += 1;
        let mut pipe = TracePipeState::new();
        assert_eq!(pipe.read_from_snapshot(&[e1, late], &mut full), l1_len);
        assert_eq!(pipe.cursor, e1.ticket);
        assert_eq!(pipe.read_from_snapshot(&snap, &mut full), l2_len);
        assert_eq!(pipe.cursor, e2.ticket);
        late.ticket += 10; // legitimate loss from wrap or clear before the first slot
        assert_eq!(pipe.read_from_snapshot(&[late], &mut full), l2_len);
        assert_eq!(pipe.cursor, late.ticket);
    }
}
