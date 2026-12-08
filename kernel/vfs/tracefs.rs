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
    kernel_core::process::current_pid()
        .and_then(|pid| {
            kernel_core::process::with_process_ref(pid, |p| {
                let proc = p.lock();
                proc.user_ns.is_root()
                    && proc
                        .try_credentials_read()
                        .map(|c| c.euid == 0)
                        .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

/// Configurable per-CPU trace buffer size reported by `buffer_size_kb` (default 64 KiB).
static TRACE_BUFFER_SIZE_KB: AtomicU64 = AtomicU64::new(64);

const TRACE_INO_EVENTS_DIR: u64 = 100;
const TRACE_INO_EVENTS_ENABLE: u64 = 101;
const TRACE_INO_CATEGORY_BASE: u64 = 110;
const TRACE_INO_EVENT_BASE: u64 = 1000;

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
    pipe_cursor: AtomicU64,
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
                out.try_push_str("nop function function_graph kprobe uprobe\n")
                    .map_err(|_| FsError::NoMem)?;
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
                entries.try_reserve_exact(64).map_err(|_| FsError::NoMem)?;
                for _ in 0..64 {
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
            TraceFileKind::BufferSizeKb => {
                writeln!(&mut out, "{}", TRACE_BUFFER_SIZE_KB.load(Ordering::Acquire))
                    .map_err(|_| FsError::NoMem)?;
            }
            TraceFileKind::BufferTotalSizeKb => {
                let per_cpu = TRACE_BUFFER_SIZE_KB.load(Ordering::Acquire);
                let cpus = u64::from(kernel_core::online_cpu_mask().count_ones().max(1));
                writeln!(&mut out, "{}", per_cpu.saturating_mul(cpus))
                    .map_err(|_| FsError::NoMem)?;
            }
            TraceFileKind::TracePipe => {
                let mut entries = AdmittedVec::new(HeapClass::Vfs);
                entries.try_reserve_exact(64).map_err(|_| FsError::NoMem)?;
                for _ in 0..64 {
                    entries
                        .try_push(trace::ring::TraceRingEntry::empty())
                        .map_err(|_| FsError::NoMem)?;
                }
                let n = trace::ring::snapshot_trace_ring(entries.as_mut_slice());
                let prev_cursor = self.pipe_cursor.load(Ordering::Acquire);
                let mut max_ticket = prev_cursor;
                for entry in &entries.as_slice()[..n] {
                    if entry.ticket <= prev_cursor {
                        continue;
                    }
                    if entry.ticket > max_ticket {
                        max_ticket = entry.ticket;
                    }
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
                if max_ticket > prev_cursor {
                    self.pipe_cursor.fetch_max(max_ticket, Ordering::AcqRel);
                }
            }
            TraceFileKind::TraceMarker => return Err(FsError::PermDenied),
        }
        Ok(out)
    }

    fn apply_set_event(&self, text: &str) -> Result<(), FsError> {
        let trimmed = text.trim();
        let tps = trace::tracepoints().map_err(|_| FsError::PermDenied)?;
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
        if flags.is_readable()
            && matches!(self.kind, TraceFileKind::Trace | TraceFileKind::TracePipe)
            && !caller_is_root_tracing_admin()
        {
            return Err(FsError::PermDenied);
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
        let content = self.render_content()?;
        let bytes = content.as_bytes();
        // `trace_pipe` is a streaming consumer: each read returns newly arrived entries
        // starting from byte 0 of the drained batch regardless of file offset.
        if self.kind == TraceFileKind::TracePipe {
            let n = bytes.len().min(buf.len());
            buf[..n].copy_from_slice(&bytes[..n]);
            return Ok(n);
        }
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
                trace::ring::set_current_tracer(kind);
                Ok(data.len())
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
                    trace::probes::apply_kprobe_event_line(line).map_err(|e| match e {
                        trace::probes::ProbeError::NotFound => FsError::NotFound,
                        trace::probes::ProbeError::AlreadyExists => FsError::Exists,
                        trace::probes::ProbeError::TableFull => FsError::NoSpace,
                        trace::probes::ProbeError::InvalidSpec => FsError::Invalid,
                    })?;
                }
                Ok(data.len())
            }
            TraceFileKind::UprobeEvents => {
                let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
                for line in text.lines() {
                    trace::probes::apply_uprobe_event_line(line).map_err(|e| match e {
                        trace::probes::ProbeError::NotFound => FsError::NotFound,
                        trace::probes::ProbeError::AlreadyExists => FsError::Exists,
                        trace::probes::ProbeError::TableFull => FsError::NoSpace,
                        trace::probes::ProbeError::InvalidSpec => FsError::Invalid,
                    })?;
                }
                Ok(data.len())
            }
            TraceFileKind::BufferSizeKb => {
                let text = core::str::from_utf8(data).map_err(|_| FsError::Invalid)?;
                let kb: u64 = text.trim().parse().map_err(|_| FsError::Invalid)?;
                if kb == 0 || kb > 65536 {
                    return Err(FsError::Invalid);
                }
                TRACE_BUFFER_SIZE_KB.store(kb, Ordering::Release);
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
            TraceFileKind::KprobeEvents => {
                trace::probes::clear_kprobes();
                Ok(())
            }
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
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
        let tps = trace::tracepoints().map_err(|e| match e {
            trace::TraceError::AccessDenied => FsError::PermDenied,
            _ => FsError::NoMem,
        })?;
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
        let tps = trace::tracepoints().map_err(|_| FsError::PermDenied)?;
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
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
        let tps = trace::tracepoints().map_err(|e| match e {
            trace::TraceError::AccessDenied => FsError::PermDenied,
            _ => FsError::NoMem,
        })?;
        let Some(tp) = tps
            .iter()
            .filter(|tp| tp.category == self.category)
            .nth(offset)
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
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, false))
    }
    fn readdir(&self, offset: usize) -> Result<Option<(usize, DirEntry)>, FsError> {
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
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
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
}

impl TraceFs {
    pub fn try_new() -> Result<Arc<Self>, FsError> {
        let fs_id = alloc_tracefs_id()?;
        let root = alloc_trace_inode(|charge| TraceFsRootInode {
            fs_id,
            _heap_charge: charge,
        })?;
        Arc::try_new(Self { fs_id, root }).map_err(|_| FsError::NoMem)
    }
}

impl FileSystem for TraceFs {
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
                pipe_cursor: AtomicU64::new(0),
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
            let tps = trace::tracepoints().map_err(|e| match e {
                trace::TraceError::AccessDenied => FsError::PermDenied,
                _ => FsError::NoMem,
            })?;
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
        // 1. Dynamic kprobe/kretprobe + uprobe/uretprobe registration, dispatch, and formatting.
        trace::probes::clear_kprobes();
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
            alloc::string::String::from(core::str::from_utf8(&buf[..n]).expect("utf8"))
        };

        // 1. `buffer_size_kb` and `buffer_total_size_kb`
        let bsz = fs.lookup(&root, "buffer_size_kb").expect("buffer_size_kb");
        let btot = fs
            .lookup(&root, "buffer_total_size_kb")
            .expect("buffer_total_size_kb");
        assert_eq!(read_str(&bsz), "64\n");
        let tot_val: u64 = read_str(&btot).trim().parse().expect("u64");
        assert!(tot_val >= 64);
        assert_eq!(btot.write_at(0, b"128\n"), Err(FsError::PermDenied));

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
    }
}
