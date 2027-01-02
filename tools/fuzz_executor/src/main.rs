//! Nilix Fuzzing Executor - Phase 2
//!
//! Isolated fork-per-sequence executor that runs sequences of Nilix syscalls and
//! measures KCOV coverage without truncating status or coverage counts through
//! an 8-bit process exit byte.

use anyhow::{bail, Context, Result};
use nix::sys::signal::Signal;
use nix::sys::wait::{waitpid, WaitStatus};
use nix::unistd::{close, fork, ForkResult, Pid};
use std::ffi::CStr;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

// Syscall numbers for Nilix KCOV
const SYS_KCOV_INIT: i64 = 520;
const SYS_KCOV_ENABLE: i64 = 521;
const SYS_KCOV_DISABLE: i64 = 522;
const SYS_KCOV_DUMP: i64 = 523;
#[allow(dead_code)]
const SYS_KCOV_RESET: i64 = 524;

// KCOV buffer size (bytes)
const KCOV_BUFFER_SIZE: usize = 4096;

// Completion pipe protocol constants
const COMPLETION_MAGIC: [u8; 8] = *b"NLFZEX01";
const COMPLETION_RECORD_SIZE: usize = 24;
const COMPLETION_KIND_OK: u32 = 1;
const COMPLETION_KIND_KCOV_FAILED: u32 = 2;
const GUARDED_PIPE_MIN_FD: libc::c_int = 256;
const CHILD_EXIT_OK: i32 = 0;
const CHILD_EXIT_PIPE_WRITE_FAILED: i32 = 2;

/// KCOV lifecycle stage for structured setup/teardown error reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KcovStage {
    Init,
    Enable,
    Disable,
    Dump,
}

impl KcovStage {
    fn to_wire(self) -> u32 {
        match self {
            Self::Init => 1,
            Self::Enable => 2,
            Self::Disable => 3,
            Self::Dump => 4,
        }
    }

    fn from_wire(code: u32) -> Option<Self> {
        match code {
            1 => Some(Self::Init),
            2 => Some(Self::Enable),
            3 => Some(Self::Disable),
            4 => Some(Self::Dump),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Init => "kcov_init",
            Self::Enable => "kcov_enable",
            Self::Disable => "kcov_disable",
            Self::Dump => "kcov_dump",
        }
    }
}

/// Typed, full-width child completion message sent over the dedicated pipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompletionRecord {
    Completed { edge_count: u64 },
    KcovFailed { stage: KcovStage, return_code: i64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CompletionDecodeError {
    Missing,
    Truncated { actual: usize, expected: usize },
    Oversized { actual: usize, expected: usize },
    InvalidMagic,
    InvalidKind(u32),
    InvalidStage(u32),
    NegativeCompletedCount(i64),
    CountOverflow(u64),
}

impl std::fmt::Display for CompletionDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing => write!(f, "missing child completion record"),
            Self::Truncated { actual, expected } => write!(
                f,
                "truncated child completion record ({actual} of {expected} bytes)"
            ),
            Self::Oversized { actual, expected } => write!(
                f,
                "oversized child completion record ({actual} bytes, expected {expected})"
            ),
            Self::InvalidMagic => write!(f, "invalid completion record magic"),
            Self::InvalidKind(kind) => write!(f, "unknown completion record kind {kind}"),
            Self::InvalidStage(stage) => write!(f, "invalid completion record stage {stage}"),
            Self::NegativeCompletedCount(val) => {
                write!(f, "negative edge count {val} in completion record")
            }
            Self::CountOverflow(val) => {
                write!(f, "completion edge count {val} overflows host usize")
            }
        }
    }
}

impl CompletionRecord {
    fn encode(self) -> [u8; COMPLETION_RECORD_SIZE] {
        let mut out = [0u8; COMPLETION_RECORD_SIZE];
        out[..8].copy_from_slice(&COMPLETION_MAGIC);
        match self {
            Self::Completed { edge_count } => {
                out[8..12].copy_from_slice(&COMPLETION_KIND_OK.to_le_bytes());
                out[12..16].copy_from_slice(&0u32.to_le_bytes());
                out[16..24].copy_from_slice(&edge_count.to_le_bytes());
            }
            Self::KcovFailed { stage, return_code } => {
                out[8..12].copy_from_slice(&COMPLETION_KIND_KCOV_FAILED.to_le_bytes());
                out[12..16].copy_from_slice(&stage.to_wire().to_le_bytes());
                out[16..24].copy_from_slice(&return_code.to_le_bytes());
            }
        }
        out
    }

    fn decode(bytes: &[u8]) -> std::result::Result<Self, CompletionDecodeError> {
        if bytes.is_empty() {
            return Err(CompletionDecodeError::Missing);
        }
        if bytes.len() < COMPLETION_RECORD_SIZE {
            return Err(CompletionDecodeError::Truncated {
                actual: bytes.len(),
                expected: COMPLETION_RECORD_SIZE,
            });
        }
        if bytes.len() > COMPLETION_RECORD_SIZE {
            return Err(CompletionDecodeError::Oversized {
                actual: bytes.len(),
                expected: COMPLETION_RECORD_SIZE,
            });
        }
        if bytes[..8] != COMPLETION_MAGIC {
            return Err(CompletionDecodeError::InvalidMagic);
        }
        let kind = u32::from_le_bytes(bytes[8..12].try_into().expect("4-byte kind"));
        let stage_raw = u32::from_le_bytes(bytes[12..16].try_into().expect("4-byte stage"));
        match kind {
            COMPLETION_KIND_OK => {
                if stage_raw != 0 {
                    return Err(CompletionDecodeError::InvalidStage(stage_raw));
                }
                let raw_signed =
                    i64::from_le_bytes(bytes[16..24].try_into().expect("8-byte payload"));
                if raw_signed < 0 {
                    return Err(CompletionDecodeError::NegativeCompletedCount(raw_signed));
                }
                let edge_count = raw_signed as u64;
                let _ = usize::try_from(edge_count)
                    .map_err(|_| CompletionDecodeError::CountOverflow(edge_count))?;
                Ok(Self::Completed { edge_count })
            }
            COMPLETION_KIND_KCOV_FAILED => {
                let stage = KcovStage::from_wire(stage_raw)
                    .ok_or(CompletionDecodeError::InvalidStage(stage_raw))?;
                let return_code =
                    i64::from_le_bytes(bytes[16..24].try_into().expect("8-byte payload"));
                Ok(Self::KcovFailed { stage, return_code })
            }
            other => Err(CompletionDecodeError::InvalidKind(other)),
        }
    }
}

/// Host identity probed before permitting raw Nilix syscall execution.
#[derive(Debug, Clone, PartialEq, Eq)]
struct HostIdentity {
    compile_target_os: &'static str,
    compile_target_arch: &'static str,
    runtime_sysname: String,
}

fn detect_host_identity() -> Result<HostIdentity> {
    let mut uts: libc::utsname = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::uname(&mut uts) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error()).context("uname() host verification failed");
    }
    let runtime_sysname = unsafe { CStr::from_ptr(uts.sysname.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(HostIdentity {
        compile_target_os: std::env::consts::OS,
        compile_target_arch: std::env::consts::ARCH,
        runtime_sysname,
    })
}

fn verify_nilix_host_identity(identity: &HostIdentity) -> Result<()> {
    if identity.compile_target_arch != "x86_64" {
        bail!(
            "refusing to execute raw Nilix x86_64 syscalls on unsupported architecture '{}'",
            identity.compile_target_arch
        );
    }
    let is_verified_nilix = identity.compile_target_os == "nilix"
        || matches!(identity.runtime_sysname.as_str(), "Nilix" | "Zero-OS");
    if !is_verified_nilix {
        bail!(
            "refusing to fork and invoke raw Nilix syscalls on unsupported host OS '{}' (target_os='{}'); native execution requires a verified Nilix guest kernel",
            identity.runtime_sysname,
            identity.compile_target_os
        );
    }
    Ok(())
}

/// Represents a single syscall with arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SyscallSpec {
    num: i64,
    args: [u64; 6],
}

impl SyscallSpec {
    /// Parse from a line: "syscall_num arg0 arg1 arg2 arg3 arg4 arg5"
    fn parse(line: &str) -> Result<Self> {
        let parts: Vec<&str> = line.split_whitespace().collect();

        if parts.is_empty() {
            bail!("Empty line");
        }

        let num = if let Some(stripped) = parts[0].strip_prefix("0x") {
            i64::from_str_radix(stripped, 16).context("Failed to parse syscall number")?
        } else {
            parts[0]
                .parse::<i64>()
                .context("Failed to parse syscall number")?
        };

        let mut args = [0u64; 6];
        for (i, part) in parts.iter().skip(1).take(6).enumerate() {
            args[i] = if let Some(stripped) = part.strip_prefix("0x") {
                u64::from_str_radix(stripped, 16).context(format!("Failed to parse arg{}", i))?
            } else {
                part.parse::<u64>()
                    .context(format!("Failed to parse arg{}", i))?
            };
        }

        Ok(SyscallSpec { num, args })
    }
}

/// Outcome of executing a syscall sequence in an isolated child process.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExecutionResult {
    /// Completed syscall sequence and decoded full-width coverage count.
    Ok { edge_count: usize, duration_us: u64 },
    /// Child process terminated due to an unhandled signal.
    Crash { signal: Signal, duration_us: u64 },
    /// Child process exceeded the execution deadline and was killed.
    Timeout { duration_us: u64 },
    /// KCOV setup, control, or dump syscall returned a negative error code.
    KcovFailed {
        stage: KcovStage,
        return_code: i64,
        error: String,
    },
    /// Child exited normally before emitting a completion record.
    PrematureExit { exit_code: i32, duration_us: u64 },
    /// Missing/truncated/malformed completion record or abnormal child exit code.
    ProtocolError {
        exit_code: i32,
        error: String,
        duration_us: u64,
    },
}

/// Backend abstraction separating verified Nilix raw syscalls from host-safe mock tests.
trait SyscallBackend {
    fn verify_environment(&self) -> Result<()>;
    fn kcov_init(&mut self, buffer_size: usize) -> i64;
    fn kcov_enable(&mut self) -> i64;
    fn execute_syscall(&mut self, spec: &SyscallSpec, completion_fd: RawFd) -> i64;
    fn kcov_disable(&mut self) -> i64;
    fn kcov_dump(&mut self, coverage_buf: &mut [u8]) -> i64;
}

/// Production Nilix guest backend (guarded by host-OS verification).
struct NativeNilixBackend {
    verified: bool,
}

impl NativeNilixBackend {
    #[cfg(test)]
    fn new() -> Self {
        Self { verified: false }
    }

    fn verified_for_current_host() -> Result<Self> {
        let identity = detect_host_identity()?;
        verify_nilix_host_identity(&identity)?;
        Ok(Self { verified: true })
    }

    fn invoke_raw(&self, num: i64, args: [u64; 6]) -> i64 {
        assert!(
            self.verified,
            "attempted raw Nilix syscall without passing host OS verification"
        );
        unsafe { raw_nilix_syscall(num, args[0], args[1], args[2], args[3], args[4], args[5]) }
    }
}

impl SyscallBackend for NativeNilixBackend {
    fn verify_environment(&self) -> Result<()> {
        if !self.verified {
            let identity = detect_host_identity()?;
            verify_nilix_host_identity(&identity)?;
            bail!("NativeNilixBackend must be constructed via verified_for_current_host()");
        }
        Ok(())
    }

    fn kcov_init(&mut self, buffer_size: usize) -> i64 {
        self.invoke_raw(SYS_KCOV_INIT, [buffer_size as u64, 0, 0, 0, 0, 0])
    }

    fn kcov_enable(&mut self) -> i64 {
        self.invoke_raw(SYS_KCOV_ENABLE, [0; 6])
    }

    fn execute_syscall(&mut self, spec: &SyscallSpec, _completion_fd: RawFd) -> i64 {
        self.invoke_raw(spec.num, spec.args)
    }

    fn kcov_disable(&mut self) -> i64 {
        self.invoke_raw(SYS_KCOV_DISABLE, [0; 6])
    }

    fn kcov_dump(&mut self, coverage_buf: &mut [u8]) -> i64 {
        // M11a-002: pass a uniquely borrowed mutable buffer (`as_mut_ptr()`) for kernel copyout.
        self.invoke_raw(
            SYS_KCOV_DUMP,
            [
                coverage_buf.as_mut_ptr() as u64,
                coverage_buf.len() as u64,
                0,
                0,
                0,
                0,
            ],
        )
    }
}

/// Raw x86-64 syscall instruction wrapper with explicit `rcx` and `r11` clobbers.
#[cfg(target_arch = "x86_64")]
unsafe fn raw_nilix_syscall(num: i64, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64) -> i64 {
    let ret: i64;
    std::arch::asm!(
        "syscall",
        in("rax") num,
        in("rdi") a0,
        in("rsi") a1,
        in("rdx") a2,
        in("r10") a3,
        in("r8") a4,
        in("r9") a5,
        lateout("rax") ret,
        lateout("rcx") _,
        lateout("r11") _,
        options(nostack)
    );
    ret
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn raw_nilix_syscall(
    _num: i64,
    _a0: u64,
    _a1: u64,
    _a2: u64,
    _a3: u64,
    _a4: u64,
    _a5: u64,
) -> i64 {
    unreachable!("raw Nilix syscalls are only supported on x86_64")
}

fn create_cloexec_pipe() -> std::io::Result<(RawFd, RawFd)> {
    let mut fds = [-1 as libc::c_int; 2];
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // Keep the parent's read end non-blocking so completion-record reads are
    // strictly bounded by `poll(..., deadline)` even if another process still
    // holds a copy of the write end.
    let flags = unsafe { libc::fcntl(fds[0], libc::F_GETFL) };
    if flags < 0 || unsafe { libc::fcntl(fds[0], libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        let err = std::io::Error::last_os_error();
        let _ = close(fds[0]);
        let _ = close(fds[1]);
        return Err(err);
    }
    Ok((fds[0], fds[1]))
}

/// Relocate the child's completion pipe descriptor away from low FD numbers.
fn relocate_completion_fd(fd: RawFd) -> RawFd {
    let duplicated = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, GUARDED_PIPE_MIN_FD) };
    if duplicated >= 0 {
        let _ = close(fd);
        duplicated
    } else {
        fd
    }
}

fn write_all_fd(fd: RawFd, mut bytes: &[u8]) -> std::io::Result<()> {
    while !bytes.is_empty() {
        let written =
            unsafe { libc::write(fd, bytes.as_ptr().cast::<libc::c_void>(), bytes.len()) };
        if written > 0 {
            bytes = &bytes[written as usize..];
        } else if written == 0 {
            return Err(std::io::Error::from_raw_os_error(libc::EIO));
        } else {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
    Ok(())
}

enum PipeReadOutcome {
    Complete(Vec<u8>),
    TimedOut,
}

fn read_bounded_fd_until(
    fd: RawFd,
    max_bytes: usize,
    deadline: Instant,
) -> std::io::Result<PipeReadOutcome> {
    let mut out = Vec::with_capacity(max_bytes);
    let mut chunk = [0u8; 64];
    while out.len() < max_bytes {
        let to_read = chunk.len().min(max_bytes - out.len());
        let read_rc = unsafe { libc::read(fd, chunk.as_mut_ptr().cast::<libc::c_void>(), to_read) };
        if read_rc > 0 {
            out.extend_from_slice(&chunk[..read_rc as usize]);
        } else if read_rc == 0 {
            return Ok(PipeReadOutcome::Complete(out));
        } else {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            if err.kind() == std::io::ErrorKind::WouldBlock {
                let now = Instant::now();
                if now >= deadline {
                    return Ok(PipeReadOutcome::TimedOut);
                }
                let rem_ms = deadline
                    .saturating_duration_since(now)
                    .as_millis()
                    .clamp(1, i32::MAX as u128) as libc::c_int;
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let poll_rc = unsafe { libc::poll(&mut pfd, 1, rem_ms) };
                if poll_rc < 0 {
                    let poll_err = std::io::Error::last_os_error();
                    if poll_err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(poll_err);
                }
                // Even on `poll_rc == 0`, loop back so the top performs one
                // final non-blocking `read` and enforces `now >= deadline`
                // uniformly (handling sub-ms truncation and >i32::MAX sleeps).
                continue;
            }
            return Err(err);
        }
    }
    Ok(PipeReadOutcome::Complete(out))
}

fn kill_process_group_only(child: Pid) {
    let raw = child.as_raw();
    if raw > 0 {
        unsafe {
            let _ = libc::kill(-raw, libc::SIGKILL);
        }
    }
}

fn reap_child_blocking(child: Pid) -> nix::Result<WaitStatus> {
    loop {
        match waitpid(child, None) {
            Err(nix::errno::Errno::EINTR) => continue,
            other => return other,
        }
    }
}

fn kill_and_reap_child(child: Pid) {
    kill_process_group_only(child);
    let _ = nix::sys::signal::kill(child, Signal::SIGKILL);
    let _ = reap_child_blocking(child);
}

/// Execute a sequence of Nilix syscalls against the verified native Nilix kernel.
fn execute_sequence(sequence: &[SyscallSpec], timeout_ms: u64) -> Result<ExecutionResult> {
    let mut backend = NativeNilixBackend::verified_for_current_host()?;
    execute_sequence_with_backend(sequence, timeout_ms, &mut backend, None)
}

/// Execute a sequence in an isolated child process using the supplied backend.
///
/// Environment verification runs strictly BEFORE creating pipes or calling `fork()`.
fn execute_sequence_with_backend<B: SyscallBackend>(
    sequence: &[SyscallSpec],
    timeout_ms: u64,
    backend: &mut B,
    fork_counter: Option<&AtomicUsize>,
) -> Result<ExecutionResult> {
    backend.verify_environment()?;

    const MAX_TIMEOUT_MS: u64 = 86_400_000;
    if timeout_ms > MAX_TIMEOUT_MS {
        bail!("timeout_ms {timeout_ms} exceeds maximum {MAX_TIMEOUT_MS}");
    }

    let (read_fd, write_fd) = create_cloexec_pipe().context("failed to create completion pipe")?;

    let start = Instant::now();
    let deadline = start
        .checked_add(Duration::from_millis(timeout_ms))
        .ok_or_else(|| {
            let _ = close(read_fd);
            let _ = close(write_fd);
            anyhow::anyhow!("timeout_ms {timeout_ms} overflows Instant")
        })?;
    // Pre-allocate the child's KCOV buffer BEFORE `fork()` so the post-fork
    // child never touches heap allocator locks (async-signal-safe in
    // multi-threaded hosted test binaries).
    let mut coverage_buf = vec![0u8; KCOV_BUFFER_SIZE];

    if let Some(counter) = fork_counter {
        counter.fetch_add(1, Ordering::SeqCst);
    }

    let fork_res = unsafe { fork() };
    let fork_res = match fork_res {
        Ok(res) => res,
        Err(err) => {
            let _ = close(read_fd);
            let _ = close(write_fd);
            return Err(anyhow::anyhow!("fork failed: {err}"));
        }
    };

    match fork_res {
        ForkResult::Parent { child } => {
            drop(coverage_buf);
            let _ = close(write_fd);
            // Establish child's own process group from both sides (ignoring
            // races where the child already called setpgid or exited).
            unsafe {
                let _ = libc::setpgid(child.as_raw(), child.as_raw());
            }
            let outcome = wait_for_child_and_decode(child, read_fd, start, deadline);
            let _ = close(read_fd);
            outcome
        }
        ForkResult::Child => {
            unsafe {
                let _ = libc::setpgid(0, 0);
            }
            let _ = close(read_fd);
            let guarded_write_fd = relocate_completion_fd(write_fd);
            let record =
                execute_sequence_child(sequence, backend, &mut coverage_buf, guarded_write_fd);
            let encoded = record.encode();
            let exit_code = if write_all_fd(guarded_write_fd, &encoded).is_ok() {
                CHILD_EXIT_OK
            } else {
                CHILD_EXIT_PIPE_WRITE_FAILED
            };
            let _ = close(guarded_write_fd);
            unsafe {
                libc::_exit(exit_code);
            }
        }
    }
}

fn wait_for_child_and_decode(
    child: Pid,
    read_fd: RawFd,
    start: Instant,
    deadline: Instant,
) -> Result<ExecutionResult> {
    loop {
        // Probe child termination with `WNOWAIT` first so the zombie keeps
        // BOTH `child`'s PID and PGID pinned while we SIGKILL any surviving
        // grandchildren in `-child`, completely closing the PID/PGID reuse
        // race before `waitpid` reaps `child`.
        let mut siginfo: libc::siginfo_t = unsafe { core::mem::zeroed() };
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                child.as_raw() as libc::id_t,
                &mut siginfo,
                libc::WEXITED | libc::WNOWAIT | libc::WNOHANG,
            )
        };
        if rc == 0 {
            let exited_pid = unsafe { siginfo.si_pid() };
            if exited_pid != 0 {
                // Child is now an unreaped zombie pinning its PGID. Terminate
                // any grandchildren in its process group before reaping it.
                kill_process_group_only(child);
                match reap_child_blocking(child) {
                    Ok(WaitStatus::Exited(_, exit_code)) => {
                        let duration_us = start.elapsed().as_micros() as u64;
                        match read_bounded_fd_until(read_fd, COMPLETION_RECORD_SIZE + 1, deadline)
                            .context("failed to read child completion pipe")?
                        {
                            PipeReadOutcome::Complete(payload) => {
                                return Ok(classify_exited_child(exit_code, &payload, duration_us));
                            }
                            PipeReadOutcome::TimedOut => {
                                let duration_us = start.elapsed().as_micros() as u64;
                                return Ok(ExecutionResult::Timeout { duration_us });
                            }
                        }
                    }
                    Ok(WaitStatus::Signaled(_, signal, _)) => {
                        let duration_us = start.elapsed().as_micros() as u64;
                        return Ok(ExecutionResult::Crash {
                            signal,
                            duration_us,
                        });
                    }
                    Ok(other) => {
                        return Err(anyhow::anyhow!(
                            "unexpected waitpid status after WEXITED: {other:?}"
                        ));
                    }
                    Err(err) => {
                        return Err(anyhow::anyhow!("waitpid reap failed: {err}"));
                    }
                }
            }

            let now = Instant::now();
            if now >= deadline {
                kill_and_reap_child(child);
                let duration_us = start.elapsed().as_micros() as u64;
                return Ok(ExecutionResult::Timeout { duration_us });
            }
            std::thread::sleep(Duration::from_millis(5).min(deadline - now));
            continue;
        }

        let err = std::io::Error::last_os_error();
        match err.raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::ECHILD) => {
                return Err(anyhow::anyhow!("waitid failed (child already gone): {err}"));
            }
            _ => {
                kill_and_reap_child(child);
                return Err(anyhow::anyhow!("waitid failed: {err}"));
            }
        }
    }
}

fn classify_exited_child(exit_code: i32, payload: &[u8], duration_us: u64) -> ExecutionResult {
    match CompletionRecord::decode(payload) {
        Err(CompletionDecodeError::Missing) => ExecutionResult::PrematureExit {
            exit_code,
            duration_us,
        },
        Err(decode_err) => ExecutionResult::ProtocolError {
            exit_code,
            error: decode_err.to_string(),
            duration_us,
        },
        Ok(_record) if exit_code != CHILD_EXIT_OK => ExecutionResult::ProtocolError {
            exit_code,
            error: format!(
                "child exited with unexpected non-zero status {exit_code} after writing completion record"
            ),
            duration_us,
        },
        Ok(CompletionRecord::Completed { edge_count }) => ExecutionResult::Ok {
            edge_count: edge_count as usize,
            duration_us,
        },
        Ok(CompletionRecord::KcovFailed { stage, return_code }) => ExecutionResult::KcovFailed {
            stage,
            return_code,
            error: format!("{} failed with return code {}", stage.as_str(), return_code),
        },
    }
}

/// Run KCOV setup, fuzzed syscall sequence, disable, and dump into `coverage_buf`.
fn execute_sequence_child<B: SyscallBackend>(
    sequence: &[SyscallSpec],
    backend: &mut B,
    coverage_buf: &mut [u8],
    completion_fd: RawFd,
) -> CompletionRecord {
    // Runs inside a post-fork child: avoid heap allocation and stdio locks
    // (`eprintln!`) so multi-threaded callers cannot deadlock on stderr/malloc.
    let ret = backend.kcov_init(coverage_buf.len());
    if ret < 0 {
        return CompletionRecord::KcovFailed {
            stage: KcovStage::Init,
            return_code: ret,
        };
    }

    let ret = backend.kcov_enable();
    if ret < 0 {
        return CompletionRecord::KcovFailed {
            stage: KcovStage::Enable,
            return_code: ret,
        };
    }

    for spec in sequence {
        let _ = backend.execute_syscall(spec, completion_fd);
    }

    let ret = backend.kcov_disable();
    if ret < 0 {
        return CompletionRecord::KcovFailed {
            stage: KcovStage::Disable,
            return_code: ret,
        };
    }

    let edge_count = backend.kcov_dump(coverage_buf);
    if edge_count < 0 {
        return CompletionRecord::KcovFailed {
            stage: KcovStage::Dump,
            return_code: edge_count,
        };
    }

    CompletionRecord::Completed {
        edge_count: edge_count as u64,
    }
}

/// Load syscall sequence from file.
fn load_sequence(path: &Path) -> Result<Vec<SyscallSpec>> {
    let file = File::open(path).context(format!("Failed to open {}", path.display()))?;

    let reader = BufReader::new(file);
    let mut sequence = Vec::new();

    for (line_num, line) in reader.lines().enumerate() {
        let line = line?;
        let line = line.trim();

        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        match SyscallSpec::parse(line) {
            Ok(spec) => sequence.push(spec),
            Err(e) => {
                eprintln!(
                    "Warning: Failed to parse line {}: {} (error: {})",
                    line_num + 1,
                    line,
                    e
                );
            }
        }
    }

    if sequence.is_empty() {
        bail!("No valid syscalls found in {}", path.display());
    }

    Ok(sequence)
}

/// Print execution result.
fn print_result(path: &Path, result: &ExecutionResult) {
    match result {
        ExecutionResult::Ok {
            edge_count,
            duration_us,
        } => {
            println!(
                "[OK] {} - {} edges in {}μs",
                path.display(),
                edge_count,
                duration_us
            );
        }
        ExecutionResult::Crash {
            signal,
            duration_us,
        } => {
            println!(
                "[CRASH] {} - signal {:?} after {}μs",
                path.display(),
                signal,
                duration_us
            );
        }
        ExecutionResult::Timeout { duration_us } => {
            println!(
                "[TIMEOUT] {} - exceeded limit at {}μs",
                path.display(),
                duration_us
            );
        }
        ExecutionResult::KcovFailed { error, .. } => {
            println!("[KCOV_FAIL] {} - {}", path.display(), error);
        }
        ExecutionResult::PrematureExit {
            exit_code,
            duration_us,
        } => {
            println!(
                "[PREMATURE_EXIT] {} - child exited ({}) without completion record after {}μs",
                path.display(),
                exit_code,
                duration_us
            );
        }
        ExecutionResult::ProtocolError {
            exit_code,
            error,
            duration_us,
        } => {
            println!(
                "[PROTOCOL_ERR] {} - {} (exit={}) after {}μs",
                path.display(),
                error,
                exit_code,
                duration_us
            );
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        eprintln!("Usage: {} <sequence.txt> [timeout_ms]", args[0]);
        eprintln!();
        eprintln!("Examples:");
        eprintln!("  {} sequences/test1.txt", args[0]);
        eprintln!("  {} sequences/test1.txt 5000", args[0]);
        std::process::exit(1);
    }

    let sequence_path = PathBuf::from(&args[1]);
    let timeout_ms = if args.len() >= 3 {
        args[2].parse::<u64>().context("Invalid timeout value")?
    } else {
        5000
    };

    println!("=== Nilix Fuzzing Executor - Phase 2 ===");
    println!("Sequence: {}", sequence_path.display());
    println!("Timeout: {}ms", timeout_ms);
    println!();

    let sequence = load_sequence(&sequence_path)?;
    println!("Loaded {} syscalls", sequence.len());

    let result = execute_sequence(&sequence, timeout_ms)?;
    print_result(&sequence_path, &result);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    enum MockAction {
        CompleteWithDump {
            payload: Vec<u8>,
            reported_edges: Option<i64>,
        },
        FailStage {
            stage: KcovStage,
            code: i64,
        },
        PrematureExit(i32),
        TruncatedRecordAndExit {
            bytes: Vec<u8>,
            exit_code: i32,
        },
        ValidRecordThenNonZeroExit {
            edge_count: u64,
            exit_code: i32,
        },
        RaiseSignal(libc::c_int),
        ForkGrandchildHoldingPipe,
    }

    struct MockBackend {
        action: MockAction,
        observed_syscalls: usize,
        last_dump_snapshot: Vec<u8>,
    }

    impl MockBackend {
        fn new(action: MockAction) -> Self {
            Self {
                action,
                observed_syscalls: 0,
                last_dump_snapshot: Vec::new(),
            }
        }
    }

    impl SyscallBackend for MockBackend {
        fn verify_environment(&self) -> Result<()> {
            Ok(())
        }

        fn kcov_init(&mut self, _buffer_size: usize) -> i64 {
            match self.action {
                MockAction::FailStage {
                    stage: KcovStage::Init,
                    code,
                } => code,
                _ => 0,
            }
        }

        fn kcov_enable(&mut self) -> i64 {
            match self.action {
                MockAction::FailStage {
                    stage: KcovStage::Enable,
                    code,
                } => code,
                _ => 0,
            }
        }

        fn execute_syscall(&mut self, _spec: &SyscallSpec, completion_fd: RawFd) -> i64 {
            self.observed_syscalls += 1;
            match &self.action {
                MockAction::PrematureExit(code) => unsafe {
                    libc::_exit(*code);
                },
                MockAction::TruncatedRecordAndExit { bytes, exit_code } => unsafe {
                    let _ = write_all_fd(completion_fd, bytes);
                    let _ = close(completion_fd);
                    libc::_exit(*exit_code);
                },
                MockAction::ValidRecordThenNonZeroExit {
                    edge_count,
                    exit_code,
                } => unsafe {
                    let encoded = CompletionRecord::Completed {
                        edge_count: *edge_count,
                    }
                    .encode();
                    let _ = write_all_fd(completion_fd, &encoded);
                    let _ = close(completion_fd);
                    libc::_exit(*exit_code);
                },
                MockAction::RaiseSignal(sig) => unsafe {
                    libc::raise(*sig);
                    0
                },
                MockAction::ForkGrandchildHoldingPipe => unsafe {
                    let pid = libc::fork();
                    if pid == 0 {
                        // Grandchild inherits `completion_fd` and stays alive
                        // until terminated by parent's process-group SIGKILL.
                        libc::pause();
                        libc::_exit(0);
                    }
                    0
                },
                _ => 0,
            }
        }

        fn kcov_disable(&mut self) -> i64 {
            match self.action {
                MockAction::FailStage {
                    stage: KcovStage::Disable,
                    code,
                } => code,
                _ => 0,
            }
        }

        fn kcov_dump(&mut self, coverage_buf: &mut [u8]) -> i64 {
            match &self.action {
                MockAction::FailStage {
                    stage: KcovStage::Dump,
                    code,
                } => *code,
                MockAction::CompleteWithDump {
                    payload,
                    reported_edges,
                } => {
                    // Bounded kernel-style copyout into uniquely borrowed `&mut [u8]`.
                    let copy_len = payload.len().min(coverage_buf.len());
                    coverage_buf[..copy_len].copy_from_slice(&payload[..copy_len]);
                    // Only snapshot into pre-allocated capacity so post-fork
                    // children never invoke heap allocation inside `kcov_dump`.
                    if self.last_dump_snapshot.capacity() >= coverage_buf.len() {
                        self.last_dump_snapshot.clear();
                        self.last_dump_snapshot.extend_from_slice(coverage_buf);
                    }
                    reported_edges.unwrap_or_else(|| {
                        coverage_buf
                            .iter()
                            .map(|byte| i64::from(byte.count_ones()))
                            .sum()
                    })
                }
                _ => 0,
            }
        }
    }

    fn sample_sequence() -> Vec<SyscallSpec> {
        vec![SyscallSpec::parse("39 0 0 0 0 0 0").expect("valid sample syscall")]
    }

    #[test]
    fn host_verification_rejects_linux_and_accepts_only_verified_nilix_x86_64() {
        let linux_host = HostIdentity {
            compile_target_os: "linux",
            compile_target_arch: "x86_64",
            runtime_sysname: "Linux".to_string(),
        };
        let err = verify_nilix_host_identity(&linux_host).unwrap_err();
        assert!(err.to_string().contains("unsupported host OS 'Linux'"));

        let wrong_arch = HostIdentity {
            compile_target_os: "nilix",
            compile_target_arch: "aarch64",
            runtime_sysname: "Nilix".to_string(),
        };
        assert!(verify_nilix_host_identity(&wrong_arch).is_err());

        for sysname in ["Nilix", "Zero-OS"] {
            let nilix_guest = HostIdentity {
                compile_target_os: "linux",
                compile_target_arch: "x86_64",
                runtime_sysname: sysname.to_string(),
            };
            assert!(verify_nilix_host_identity(&nilix_guest).is_ok());
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn native_execution_refuses_linux_host_before_fork() {
        let fork_calls = AtomicUsize::new(0);
        let mut unverified = NativeNilixBackend::new();
        let err = execute_sequence_with_backend(
            &sample_sequence(),
            1000,
            &mut unverified,
            Some(&fork_calls),
        )
        .unwrap_err();
        assert_eq!(
            fork_calls.load(Ordering::SeqCst),
            0,
            "fork() must not run when host OS verification fails"
        );
        assert!(err.to_string().contains("unsupported host OS"));
        assert!(execute_sequence(&sample_sequence(), 1000).is_err());
    }

    #[test]
    fn setup_failures_preserve_negative_codes_without_8bit_truncation() {
        // Under 8-bit `_exit` transport, -1 became 255 (`Ok { edge_count: 255 }`)
        // and -256 became 0 (`Ok { edge_count: 0 }`). Both must report `KcovFailed`.
        for (stage, code) in [
            (KcovStage::Init, -1),
            (KcovStage::Enable, -16),
            (KcovStage::Disable, -22),
            (KcovStage::Dump, -256),
        ] {
            let mut backend = MockBackend::new(MockAction::FailStage { stage, code });
            let result =
                execute_sequence_with_backend(&sample_sequence(), 2000, &mut backend, None)
                    .unwrap();
            assert_eq!(
                result,
                ExecutionResult::KcovFailed {
                    stage,
                    return_code: code,
                    error: format!("{} failed with return code {}", stage.as_str(), code),
                }
            );
        }
    }

    #[test]
    fn premature_normal_exit_is_rejected_distinctly_from_zero_coverage_success() {
        for code in [0, 7] {
            let mut backend = MockBackend::new(MockAction::PrematureExit(code));
            let result =
                execute_sequence_with_backend(&sample_sequence(), 2000, &mut backend, None)
                    .unwrap();
            assert!(
                matches!(
                    result,
                    ExecutionResult::PrematureExit { exit_code, .. } if exit_code == code
                ),
                "expected PrematureExit({code}), got {result:?}"
            );
        }
    }

    #[test]
    fn truncated_oversized_malformed_and_nonzero_exit_records_are_rejected() {
        let mut truncated_backend = MockBackend::new(MockAction::TruncatedRecordAndExit {
            bytes: COMPLETION_MAGIC[..5].to_vec(),
            exit_code: 0,
        });
        let truncated =
            execute_sequence_with_backend(&sample_sequence(), 2000, &mut truncated_backend, None)
                .unwrap();
        assert!(
            matches!(
                truncated,
                ExecutionResult::ProtocolError { ref error, exit_code: 0, .. }
                    if error.contains("truncated")
            ),
            "expected truncated ProtocolError, got {truncated:?}"
        );

        let mut nonzero_backend = MockBackend::new(MockAction::ValidRecordThenNonZeroExit {
            edge_count: 12,
            exit_code: 3,
        });
        let nonzero =
            execute_sequence_with_backend(&sample_sequence(), 2000, &mut nonzero_backend, None)
                .unwrap();
        assert!(
            matches!(
                nonzero,
                ExecutionResult::ProtocolError { exit_code: 3, ref error, .. }
                    if error.contains("non-zero status 3")
            ),
            "expected non-zero status ProtocolError, got {nonzero:?}"
        );

        // Direct wire-decoder boundary checks (missing, oversized, bad magic, bad stage).
        assert_eq!(
            CompletionRecord::decode(&[]),
            Err(CompletionDecodeError::Missing)
        );
        assert_eq!(
            CompletionRecord::decode(&[0u8; COMPLETION_RECORD_SIZE + 1]),
            Err(CompletionDecodeError::Oversized {
                actual: COMPLETION_RECORD_SIZE + 1,
                expected: COMPLETION_RECORD_SIZE,
            })
        );
        assert_eq!(
            CompletionRecord::decode(&[0xffu8; COMPLETION_RECORD_SIZE]),
            Err(CompletionDecodeError::InvalidMagic)
        );
    }

    #[test]
    fn signal_death_is_reported_as_crash() {
        let mut backend = MockBackend::new(MockAction::RaiseSignal(libc::SIGABRT));
        let result =
            execute_sequence_with_backend(&sample_sequence(), 2000, &mut backend, None).unwrap();
        assert!(
            matches!(
                result,
                ExecutionResult::Crash {
                    signal: Signal::SIGABRT,
                    ..
                }
            ),
            "expected SIGABRT crash, got {result:?}"
        );
    }

    #[test]
    fn full_width_completion_record_preserves_counts_across_255_256_boundary() {
        for expected_edges in [0usize, 1, 255, 256, 257, 4096, 32_768, 1_048_579] {
            let mut backend = MockBackend::new(MockAction::CompleteWithDump {
                payload: vec![0xa5; 16],
                reported_edges: Some(expected_edges as i64),
            });
            let result =
                execute_sequence_with_backend(&sample_sequence(), 2000, &mut backend, None)
                    .unwrap();
            assert!(
                matches!(
                    result,
                    ExecutionResult::Ok { edge_count, .. } if edge_count == expected_edges
                ),
                "expected edge_count={expected_edges}, got {result:?}"
            );
        }
    }

    #[test]
    fn bounded_mock_copyout_mutates_buffer_in_place_without_overrun() {
        // Oversized mock payload (KCOV_BUFFER_SIZE + 128 bytes of 0xff) must clamp
        // cleanly to the mutable slice capacity (KCOV_BUFFER_SIZE * 8 = 32768 bits).
        let mut backend = MockBackend::new(MockAction::CompleteWithDump {
            payload: vec![0xff; KCOV_BUFFER_SIZE + 128],
            reported_edges: None,
        });
        backend.last_dump_snapshot = Vec::with_capacity(64);
        let mut buf = vec![0u8; 64];
        let record = execute_sequence_child(&sample_sequence(), &mut backend, &mut buf, -1);
        assert_eq!(record, CompletionRecord::Completed { edge_count: 64 * 8 });
        assert_eq!(buf.len(), 64);
        assert!(buf.iter().all(|&b| b == 0xff));
        assert_eq!(backend.last_dump_snapshot.len(), 64);
        assert_eq!(backend.observed_syscalls, 1);
    }

    #[test]
    fn completion_pipe_read_times_out_when_writer_stays_open() {
        let (read_fd, write_fd) = create_cloexec_pipe().expect("pipe");
        let record = CompletionRecord::Completed { edge_count: 7 }.encode();
        write_all_fd(write_fd, &record).expect("write 24B record");
        // Intentionally keep `write_fd` open (simulating a leaked writer) and
        // confirm `read_bounded_fd_until` returns TimedOut instead of hanging.
        let deadline = Instant::now() + Duration::from_millis(60);
        let outcome =
            read_bounded_fd_until(read_fd, COMPLETION_RECORD_SIZE + 1, deadline).expect("read");
        assert!(matches!(outcome, PipeReadOutcome::TimedOut));
        let _ = close(read_fd);
        let _ = close(write_fd);
    }

    #[test]
    fn grandchild_holding_completion_pipe_does_not_hang_parent() {
        let mut backend = MockBackend::new(MockAction::ForkGrandchildHoldingPipe);
        let result =
            execute_sequence_with_backend(&sample_sequence(), 1500, &mut backend, None).unwrap();
        assert!(
            matches!(result, ExecutionResult::Ok { edge_count: 0, .. }),
            "killing child process group must release inherited pipe write end cleanly, got {result:?}"
        );
    }

    #[test]
    fn overflowing_timeout_ms_returns_error_instead_of_panicking() {
        let mut backend = MockBackend::new(MockAction::CompleteWithDump {
            payload: Vec::new(),
            reported_edges: Some(0),
        });
        let err = execute_sequence_with_backend(&sample_sequence(), u64::MAX, &mut backend, None)
            .unwrap_err();
        assert!(err.to_string().contains("exceeds maximum"));
    }
}
