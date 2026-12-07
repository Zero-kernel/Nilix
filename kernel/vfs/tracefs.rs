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
}

impl TraceFileKind {
    const ALL: &'static [(&'static str, u64, Self)] = &[
        ("available_events", 2, Self::AvailableEvents),
        ("available_tracers", 3, Self::AvailableTracers),
        ("current_tracer", 4, Self::CurrentTracer),
        ("kprobe_events", 9, Self::KprobeEvents),
        ("set_event", 5, Self::SetEvent),
        ("trace", 6, Self::Trace),
        ("trace_marker", 7, Self::TraceMarker),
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
            Self::AvailableEvents | Self::AvailableTracers => 0o444,
            Self::TraceMarker => 0o200,
            Self::Trace => 0o600,
            Self::TracingOn
            | Self::CurrentTracer
            | Self::SetEvent
            | Self::KprobeEvents
            | Self::UprobeEvents => 0o644,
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
        let Some(&(name, ino, _)) = TraceFileKind::ALL.get(offset) else {
            return Ok(None);
        };
        Ok(Some((
            offset + 1,
            DirEntry {
                name: crate::types::try_dirent_name(name)?,
                ino,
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
                TraceFileKind::AvailableEvents | TraceFileKind::AvailableTracers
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
            && self.kind == TraceFileKind::Trace
            && !caller_is_root_tracing_admin()
        {
            return Err(FsError::PermDenied);
        }
        let inode: Arc<dyn Inode> = self;
        Ok(prepared.finalize(inode, flags, true))
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, FsError> {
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
            TraceFileKind::AvailableEvents | TraceFileKind::AvailableTracers => {
                Err(FsError::PermDenied)
            }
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
            | TraceFileKind::TraceMarker => Ok(()),
            TraceFileKind::AvailableEvents | TraceFileKind::AvailableTracers => {
                Err(FsError::PermDenied)
            }
        }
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
        if inode.as_any().is::<TraceFsRootInode>() {
            Ok(None)
        } else {
            Err(FsError::NotDir)
        }
    }

    fn lookup(&self, parent: &Arc<dyn Inode>, name: &str) -> Result<Arc<dyn Inode>, FsError> {
        if !parent.as_any().is::<TraceFsRootInode>() {
            return Err(FsError::NotDir);
        }
        let (ino, kind) = TraceFileKind::from_name(name).ok_or(FsError::NotFound)?;
        let file = alloc_trace_inode(|charge| TraceFsFileInode {
            fs_id: self.fs_id,
            ino,
            kind,
            _heap_charge: charge,
        })?;
        Ok(file as Arc<dyn Inode>)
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
}
