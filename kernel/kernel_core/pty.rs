//! Pseudo-Terminal (PTY) Subsystem & `N_TTY` Line Discipline.
//!
//! Provides POSIX/Linux-compatible PTY pairs (`/dev/ptmx` master cloning device +
//! `devpts` slave nodes `/dev/pts/<N>`) backed by a bounded, heap-accounted
//! registry and a full `N_TTY` line discipline.
//!
//! # Lock Ordering & Safety Invariants
//! - Canonical lock hierarchy: `PTY_REGISTRY -> PtyPair::inner` (never reversed).
//!   Neither lock is EVER held while acquiring `PROCESS_TABLE`, `Process`,
//!   `WaitQueue`, `wait_key`, `epoll`, `send_signal_kernel`, or executing
//!   usercopy callbacks.
//! - Every PTY pair receives a unique monotonic `generation` ID (`>= 2`) via
//!   checked `fetch_update`, preventing `WaitKey`, `epoll`, and controlling
//!   terminal (`ThreadGroup::ctty`) ABA across recycled slot indices.
//! - Heap memory for `PtyPair` and its three ring/edit buffers is admitted
//!   under `HeapClass::Vfs` before publication and released on drop.

use crate::poll::PollStatus;
use crate::process::JobGroup;
use crate::process::ProcessId;
use crate::signal::Signal;
use crate::syscall::SyscallError;
use crate::tty::{
    ConsoleTermios, ECHO, ECHOE, ECHOK, ICANON, ICRNL, ISIG, ONLCR, OPOST, TERMIOS2_SIZE,
    TERMIOS_SIZE, VEOF, VERASE, VINTR, VKILL, VMIN, VQUIT, VSTART, VSTOP, VSUSP, VTIME,
};
use crate::wait_key::{self, WaitKey};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use mm::{
    arc_charge_bytes,
    resource_ledger::{
        LedgerError, LedgerGuard, QuotaPolicy, ResourceClass, ResourceLedger, ResourcePrincipal,
    },
    try_reserve_heap, vec_charge_bytes, HeapCharge, HeapClass,
};
use spin::Mutex;

// ============================================================================
// Constants & POSIX / Linux ABI Definitions
// ============================================================================

/// Maximum number of simultaneously active PTY pairs (Linux 7.x `dev.pty.max`-aligned).
pub const MAX_PTYS: usize = 1024;
/// Global slots reserved exclusively for initial-`user_ns` host root so
/// colluding unprivileged UIDs cannot starve root logins (#442 `kc-events-tty-5`).
pub const PTY_ROOT_RESERVE: usize = 64;
/// Per-unprivileged-host-UID PTY share (1/4 of global slots, matching eventfd/epoll).
pub const PTY_MAX_PER_UID: usize = MAX_PTYS / 4;

/// Capacity (bytes) of each PTY queue (slave input, canonical edit, master input).
pub const PTY_QUEUE_CAP: usize = 4096;

/// Maximum number of committed canonical lines / EOF delimiters queued at once.
const CANON_CHUNKS_CAP: usize = 128;

/// Linux character device major for `/dev/pts/<N>` slave nodes (`UNIX98_PTY_SLAVE_MAJOR`).
pub const DEVPTS_MAJOR: u32 = 136;

/// Linux character device major/minor for `/dev/ptmx` (`TTYAUX_MAJOR`, minor 2).
pub const PTMX_MAJOR: u32 = 5;
pub const PTMX_MINOR: u32 = 2;

// Additional Linux `c_iflag` bits
pub const INLCR: u32 = 0x0040;
pub const IGNCR: u32 = 0x0080;
pub const IXON: u32 = 0x0400;

// Additional Linux `c_oflag` bits
pub const OCRNL: u32 = 0x0008;

// Additional Linux `c_lflag` bits
pub const ECHONL: u32 = 0x0040;
pub const NOFLSH: u32 = 0x0080;
pub const TOSTOP: u32 = 0x0100;
pub const ECHOCTL: u32 = 0x0200;

// Additional `c_cc` index
pub const VEOL: usize = 11;

// Linux x86_64 terminal / PTY ioctl command codes
pub const TCGETS: u64 = 0x5401;
pub const TCSETS: u64 = 0x5402;
pub const TCSETSW: u64 = 0x5403;
pub const TCSETSF: u64 = 0x5404;
pub const TCGETS2: u64 = 0x802C_542A;
pub const TCSETS2: u64 = 0x402C_542B;
pub const TCSETSW2: u64 = 0x402C_542C;
pub const TCSETSF2: u64 = 0x402C_542D;
pub const TCSBRK: u64 = 0x5409;
pub const TCXONC: u64 = 0x540A;
pub const TCFLSH: u64 = 0x540B;
pub const TIOCSCTTY: u64 = 0x540E;
pub const TIOCGPGRP: u64 = 0x540F;
pub const TIOCSPGRP: u64 = 0x5410;
pub const TIOCOUTQ: u64 = 0x5411;
pub const TIOCGWINSZ: u64 = 0x5413;
pub const TIOCSWINSZ: u64 = 0x5414;
pub const FIONREAD: u64 = 0x541B;
pub const TIOCNOTTY: u64 = 0x5422;
pub const TIOCGSID: u64 = 0x5429;
pub const TIOCGPTN: u64 = 0x8004_5430;
pub const TIOCSPTLCK: u64 = 0x4004_5431;
pub const TIOCGPTLCK: u64 = 0x8004_5439;
pub const TIOCGPTPEER: u64 = 0x5441;

/// Validate the entire ioctl word before narrowing. CLOEXEC is a descriptor
/// flag and must never become part of the peer's file status flags.
pub fn parse_peer_open_flags(raw: u64) -> Result<(u32, bool), SyscallError> {
    const O_ACCMODE: u64 = 3;
    const O_NOCTTY: u64 = 0o400;
    const O_NONBLOCK: u64 = 0o4000;
    const O_CLOEXEC: u64 = 0o2000000;
    if raw & !(O_ACCMODE | O_NOCTTY | O_NONBLOCK | O_CLOEXEC) != 0 || raw & O_ACCMODE == O_ACCMODE {
        return Err(SyscallError::EINVAL);
    }
    Ok(((raw & !O_CLOEXEC) as u32, raw & O_CLOEXEC != 0))
}

// `TCXONC` flow-control actions
pub const TCOOFF: u64 = 0;
pub const TCOON: u64 = 1;
pub const TCIOFF: u64 = 2;
pub const TCION: u64 = 3;

// `TCFLSH` selector arguments
pub const TCIFLUSH: u64 = 0;
pub const TCOFLUSH: u64 = 1;
pub const TCIOFLUSH: u64 = 2;

/// Linux `struct winsize` (8 bytes, deterministic field serialization).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinSize {
    pub ws_row: u16,
    pub ws_col: u16,
    pub ws_xpixel: u16,
    pub ws_ypixel: u16,
}

impl WinSize {
    pub const DEFAULT: Self = Self {
        ws_row: 24,
        ws_col: 80,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };

    pub fn to_bytes(self) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[0..2].copy_from_slice(&self.ws_row.to_ne_bytes());
        out[2..4].copy_from_slice(&self.ws_col.to_ne_bytes());
        out[4..6].copy_from_slice(&self.ws_xpixel.to_ne_bytes());
        out[6..8].copy_from_slice(&self.ws_ypixel.to_ne_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8; 8]) -> Self {
        Self {
            ws_row: u16::from_ne_bytes([raw[0], raw[1]]),
            ws_col: u16::from_ne_bytes([raw[2], raw[3]]),
            ws_xpixel: u16::from_ne_bytes([raw[4], raw[5]]),
            ws_ypixel: u16::from_ne_bytes([raw[6], raw[7]]),
        }
    }
}

/// Lightweight Copy handle identifying a PTY endpoint without holding an `Arc`.
/// Returned from `FileOps::pty_endpoint()` under a `Process` lock so callers
/// resolve `Arc<PtyPair>` strictly outside the `Process` lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PtyEndpointRef {
    pub index: u32,
    pub generation: u64,
    pub is_master: bool,
    opened_hangup_epoch: u64,
    /// Unique within a pair. Independent slave opens share a wait key.
    pub(crate) open_id: u64,
}

impl PtyEndpointRef {
    pub(crate) fn wait_key(self) -> WaitKey {
        if self.is_master {
            WaitKey::PtyMaster(self.generation)
        } else {
            WaitKey::PtySlave(self.generation)
        }
    }

    pub fn poll_status(self) -> PollStatus {
        match get_pty_by_generation(self.generation) {
            Some(pair) => pair.poll_status(self),
            None => PollStatus {
                hup: true,
                ..Default::default()
            },
        }
    }
}

/// Default `devpts` instance ID for legacy/direct `pty::allocate_pty` callers
/// that are not bound to a specific mounted `DevPtsFs` superblock.
pub const DEFAULT_DEVPTS_INSTANCE: u64 = 0;

/// Per-instance options applied when allocating a PTY master.
pub struct PtyAllocOptions {
    pub devpts_instance: u64,
    pub owner_uid: u32,
    pub owner_gid: u32,
    pub mode: u16,
    pub max_ptys: usize,
    /// Optional strong reference to the owning `DevPtsFs` instance kept alive
    /// for the PTY pair's lifetime so `TIOCGPTPEER` never loses its filesystem owner.
    pub owner: Option<Arc<dyn core::any::Any + Send + Sync>>,
}

/// Metadata snapshot for a live PTY slave node in `devpts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PtySlaveInfo {
    pub index: u32,
    pub generation: u64,
    pub uid: u32,
    pub gid: u32,
    pub mode: u16,
}

// ============================================================================
// Heap-Backed Fixed-Capacity Byte Ring Buffer
// ============================================================================

fn try_alloc_zeroed_buffer(len: usize) -> Result<Box<[u8]>, SyscallError> {
    let mut vec = Vec::<u8>::new();
    vec.try_reserve_exact(len)
        .map_err(|_| SyscallError::ENOMEM)?;
    vec.resize(len, 0);
    Ok(vec.into_boxed_slice())
}

struct ByteRing {
    buf: Box<[u8]>,
    head: usize,
    len: usize,
}

impl ByteRing {
    fn try_new(cap: usize) -> Result<Self, SyscallError> {
        Ok(Self {
            buf: try_alloc_zeroed_buffer(cap)?,
            head: 0,
            len: 0,
        })
    }

    #[inline]
    fn cap(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.len >= self.buf.len()
    }

    #[inline]
    fn available(&self) -> usize {
        self.buf.len().saturating_sub(self.len)
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    fn push(&mut self, byte: u8) -> bool {
        if self.len >= self.buf.len() {
            return false;
        }
        let idx = (self.head + self.len) % self.buf.len();
        self.buf[idx] = byte;
        self.len += 1;
        true
    }

    fn pop_into(&mut self, dst: &mut [u8], max_bytes: usize) -> usize {
        let take = self.len.min(dst.len()).min(max_bytes);
        if take == 0 {
            return 0;
        }
        let cap = self.buf.len();
        let first = take.min(cap - self.head);
        dst[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        if take > first {
            let rem = take - first;
            dst[first..take].copy_from_slice(&self.buf[..rem]);
        }
        self.head = (self.head + take) % cap;
        self.len -= take;
        if self.len == 0 {
            self.head = 0;
        }
        take
    }

    /// Push bytes back to the front of the ring (used for lossless `EFAULT` rollback).
    /// Returns the exact number of bytes restored (bounded by remaining ring capacity).
    fn push_front_slice(&mut self, data: &[u8]) -> usize {
        let cap = self.buf.len();
        let mut restored = 0usize;
        for &byte in data.iter().rev() {
            if self.len >= cap {
                break;
            }
            self.head = if self.head == 0 {
                cap - 1
            } else {
                self.head - 1
            };
            self.buf[self.head] = byte;
            self.len += 1;
            restored += 1;
        }
        restored
    }
}

/// Fixed-capacity ring of committed canonical chunk lengths.
/// A value of `0` represents a zero-byte `VEOF` delimiter; a positive value `n`
/// represents `n` contiguous bytes at the front of `slave_rx`.
struct CanonChunkRing {
    chunks: [u16; CANON_CHUNKS_CAP],
    head: usize,
    len: usize,
}

impl CanonChunkRing {
    const fn new() -> Self {
        Self {
            chunks: [0u16; CANON_CHUNKS_CAP],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.len >= CANON_CHUNKS_CAP
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    fn push_back(&mut self, chunk_len: u16) -> bool {
        if self.len >= CANON_CHUNKS_CAP {
            return false;
        }
        let idx = (self.head + self.len) % CANON_CHUNKS_CAP;
        self.chunks[idx] = chunk_len;
        self.len += 1;
        true
    }

    fn front(&self) -> Option<u16> {
        if self.len == 0 {
            None
        } else {
            Some(self.chunks[self.head])
        }
    }

    fn pop_front(&mut self) -> Option<u16> {
        if self.len == 0 {
            return None;
        }
        let val = self.chunks[self.head];
        self.head = (self.head + 1) % CANON_CHUNKS_CAP;
        self.len -= 1;
        if self.len == 0 {
            self.head = 0;
        }
        Some(val)
    }

    fn consume_from_front(&mut self, n: u16) -> bool {
        if self.len == 0 {
            return false;
        }
        let cur = self.chunks[self.head];
        if n >= cur {
            self.pop_front();
            true
        } else {
            self.chunks[self.head] = cur - n;
            false
        }
    }

    fn push_front(&mut self, n: u16) -> bool {
        if self.len >= CANON_CHUNKS_CAP {
            return false;
        }
        self.head = if self.head == 0 {
            CANON_CHUNKS_CAP - 1
        } else {
            self.head - 1
        };
        self.chunks[self.head] = n;
        self.len += 1;
        true
    }

    fn total_bytes(&self) -> usize {
        let mut total = 0usize;
        for i in 0..self.len {
            total = total.saturating_add(self.chunks[(self.head + i) % CANON_CHUNKS_CAP] as usize);
        }
        total
    }
}

// ============================================================================
// N_TTY Line Discipline
// ============================================================================

/// Pending signals produced by `ISIG` input processing to be delivered strictly
/// outside the PTY spinlock.
#[derive(Clone, Copy, Default)]
struct PendingSignals {
    signals: [Option<Signal>; 8],
    count: usize,
}

impl PendingSignals {
    fn push(&mut self, sig: Signal) {
        if self.count < self.signals.len() {
            self.signals[self.count] = Some(sig);
            self.count += 1;
        }
    }

    fn deliver(&self, job: JobGroup, pty_pin: Option<(usize, u64)>) {
        if job.pgid == 0 || self.count == 0 {
            return;
        }
        let attach_pin = pty_pin
            .filter(|&(_, epoch)| epoch != 0)
            .map(|(index, epoch)| crate::signal::TtyAttachPin::Pty { index, epoch });
        for i in 0..self.count {
            if let Some(sig) = self.signals[i] {
                if sig == Signal::SIGTSTP {
                    if attach_pin.is_some() {
                        crate::tty::deliver_signal_to_job_with_pin(job, sig, attach_pin);
                    }
                } else {
                    crate::tty::deliver_signal_to_job(job, sig);
                }
            }
        }
    }
}

struct NttyDiscipline {
    termios: ConsoleTermios,
    /// Bytes ready for the slave to read.
    slave_rx: ByteRing,
    /// In-progress canonical edit line (not yet terminated by `\n`, `VEOL`, or `VEOF`).
    canon_edit: Box<[u8]>,
    canon_edit_len: usize,
    /// Committed canonical chunk boundaries in `slave_rx`.
    canon_chunks: CanonChunkRing,
    /// Bytes ready for the master to read (slave writes + input echoes).
    master_rx: ByteRing,
    /// `TCXONC(TCOOFF)` slave-output suspension flag (blocks master reads until `TCOON`).
    output_stopped: bool,
    /// `TCXONC(TCOOFF)` master-output suspension flag (blocks slave reads until `TCOON`).
    master_output_stopped: bool,
    /// `TCXONC(TCIOFF)` input suspension flag.
    input_stopped: bool,
}

impl NttyDiscipline {
    fn try_new() -> Result<Self, SyscallError> {
        let mut termios = ConsoleTermios::posix_default();
        termios.c_lflag |= ECHOCTL;
        Ok(Self {
            termios,
            slave_rx: ByteRing::try_new(PTY_QUEUE_CAP)?,
            canon_edit: try_alloc_zeroed_buffer(PTY_QUEUE_CAP)?,
            canon_edit_len: 0,
            canon_chunks: CanonChunkRing::new(),
            master_rx: ByteRing::try_new(PTY_QUEUE_CAP)?,
            output_stopped: false,
            master_output_stopped: false,
            input_stopped: false,
        })
    }

    #[inline]
    fn is_canon(&self) -> bool {
        (self.termios.c_lflag & ICANON) != 0
    }

    fn flush_input(&mut self) {
        self.slave_rx.clear();
        self.canon_edit_len = 0;
        self.canon_chunks.clear();
    }

    fn flush_output(&mut self) {
        self.master_rx.clear();
    }

    fn set_termios(&mut self, next: ConsoleTermios, flush_input: bool) {
        let was_canon = self.is_canon();
        self.termios = next;
        if flush_input {
            self.flush_input();
            return;
        }
        // Transitioning from canonical to raw mode makes any in-progress edit
        // bytes immediately readable without waiting for a newline.
        if was_canon && !self.is_canon() {
            for i in 0..self.canon_edit_len {
                if !self.slave_rx.push(self.canon_edit[i]) {
                    break;
                }
            }
            self.canon_edit_len = 0;
            self.canon_chunks.clear();
        } else if !was_canon && self.is_canon() {
            // Transitioning from raw to canonical wraps any already-buffered
            // bytes as one ready chunk so they are not stranded.
            self.canon_chunks.clear();
            if !self.slave_rx.is_empty() {
                let _ = self.canon_chunks.push_back(self.slave_rx.len() as u16);
            }
        }
    }

    /// Push a single output byte toward the master, applying `OPOST`/`ONLCR`/`OCRNL`.
    /// Returns `false` if `master_rx` lacks space for the expanded output.
    fn push_output_byte(&mut self, byte: u8) -> bool {
        let oflag = self.termios.c_oflag;
        if (oflag & OPOST) != 0 {
            if byte == b'\n' && (oflag & ONLCR) != 0 {
                if self.master_rx.available() < 2 {
                    return false;
                }
                let _ = self.master_rx.push(b'\r');
                let _ = self.master_rx.push(b'\n');
                return true;
            }
            if byte == b'\r' && (oflag & OCRNL) != 0 {
                return self.master_rx.push(b'\n');
            }
        }
        self.master_rx.push(byte)
    }

    /// Best-effort echo helper (never blocks master input if master stopped reading echoes).
    fn echo_byte_best_effort(&mut self, byte: u8) {
        if byte < 0x20
            && byte != b'\n'
            && byte != b'\r'
            && byte != b'\t'
            && byte != 0x08
            && (self.termios.c_lflag & ECHOCTL) != 0
        {
            let _ = self.push_output_byte(b'^');
            let _ = self.push_output_byte(byte + 0x40);
            return;
        }
        let _ = self.push_output_byte(byte);
    }

    fn echo_erase_best_effort(&mut self, erased: u8) {
        if (self.termios.c_lflag & ECHOE) != 0 {
            let cols = if erased < 0x20
                && erased != b'\t'
                && erased != 0x08
                && (self.termios.c_lflag & ECHOCTL) != 0
            {
                2
            } else {
                1
            };
            for _ in 0..cols {
                let _ = self.master_rx.push(0x08);
                let _ = self.master_rx.push(b' ');
                let _ = self.master_rx.push(0x08);
            }
        } else {
            let _ = self.push_output_byte(self.termios.c_cc[VERASE]);
        }
    }

    /// True if master can push at least one more input byte without overflow.
    /// Maintains the liveness invariant `!slave_has_readable() => master_can_write()`
    /// even when `canon_edit_len == PTY_QUEUE_CAP - 1` (4095) and `slave_rx` is empty.
    fn master_can_write(&self) -> bool {
        if self.is_canon() {
            !self.canon_chunks.is_full()
                && (self.slave_rx.available() > self.canon_edit_len.saturating_add(1)
                    || (self.slave_rx.is_empty() && self.canon_edit_len < PTY_QUEUE_CAP))
        } else {
            !self.slave_rx.is_full()
        }
    }

    /// True if slave can write at least one byte (accounting for `OPOST | ONLCR`
    /// `\n` -> `\r\n` 2-byte expansion so `poll(POLLOUT)` never livelocks with `write`).
    fn slave_can_write(&self) -> bool {
        let needs_two = (self.termios.c_oflag & (OPOST | ONLCR)) == (OPOST | ONLCR);
        let min_room = if needs_two { 2 } else { 1 };
        self.master_rx.available() >= min_room
    }

    /// True if slave `read()` can currently return data (or a canonical EOF marker).
    fn slave_has_readable(&self) -> bool {
        if self.is_canon() {
            !self.canon_chunks.is_empty()
        } else {
            !self.slave_rx.is_empty()
        }
    }

    /// Number of bytes immediately readable by the slave (for `FIONREAD`).
    fn slave_readable_bytes(&self) -> usize {
        if self.is_canon() {
            self.canon_chunks.total_bytes()
        } else {
            self.slave_rx.len()
        }
    }

    /// Commit the current canonical edit buffer into `slave_rx` + `canon_chunks`.
    /// Returns `false` if `slave_rx` or `canon_chunks` does not have room.
    fn commit_canon_edit(&mut self) -> bool {
        if self.canon_chunks.is_full() || self.slave_rx.available() < self.canon_edit_len {
            return false;
        }
        let n = self.canon_edit_len;
        for i in 0..n {
            let ok = self.slave_rx.push(self.canon_edit[i]);
            debug_assert!(ok);
        }
        self.canon_edit_len = 0;
        let ok = self.canon_chunks.push_back(n as u16);
        debug_assert!(ok);
        true
    }

    /// Feed bytes written to the PTY master through the `N_TTY` input path.
    /// Returns `(bytes_consumed, pending_signals, echoed_to_master, committed_canon, flushed_queues)`.
    fn process_master_input(&mut self, data: &[u8]) -> (usize, PendingSignals, bool, bool, bool) {
        let mut consumed = 0usize;
        let mut pending_sigs = PendingSignals::default();
        let mut echoed = false;
        let mut committed_canon = false;
        let mut flushed_queues = false;
        let master_rx_before = self.master_rx.len();
        // Reserve 1 byte in `canon_edit` so a terminating '\n'/'VEOL' always
        // fits in an empty `slave_rx` without deadlocking at `PTY_QUEUE_CAP`.
        let max_uncommitted = self.canon_edit.len().saturating_sub(1);

        for &raw_byte in data {
            let iflag = self.termios.c_iflag;
            let lflag = self.termios.c_lflag;

            // Input CR/NL translations (`IGNCR`, `ICRNL`, `INLCR`).
            let byte = if raw_byte == b'\r' {
                if (iflag & IGNCR) != 0 {
                    consumed += 1;
                    continue;
                }
                if (iflag & ICRNL) != 0 {
                    b'\n'
                } else {
                    b'\r'
                }
            } else if raw_byte == b'\n' && (iflag & INLCR) != 0 {
                b'\r'
            } else {
                raw_byte
            };

            // Signal generation (`ISIG`).
            if (lflag & ISIG) != 0 && byte != 0 {
                let sig = if byte == self.termios.c_cc[VINTR] {
                    Some(Signal::SIGINT)
                } else if byte == self.termios.c_cc[VQUIT] {
                    Some(Signal::SIGQUIT)
                } else if byte == self.termios.c_cc[VSUSP] {
                    Some(Signal::SIGTSTP)
                } else {
                    None
                };
                if let Some(sig) = sig {
                    if (lflag & NOFLSH) == 0 {
                        self.flush_input();
                        self.flush_output();
                        flushed_queues = true;
                    }
                    if (lflag & ECHO) != 0 {
                        self.echo_byte_best_effort(byte);
                    }
                    pending_sigs.push(sig);
                    consumed += 1;
                    continue;
                }
            }

            if self.is_canon() {
                let verase = self.termios.c_cc[VERASE];
                let vkill = self.termios.c_cc[VKILL];
                let veof = self.termios.c_cc[VEOF];
                let veol = self.termios.c_cc[VEOL];

                if verase != 0 && byte == verase {
                    if self.canon_edit_len > 0 {
                        self.canon_edit_len -= 1;
                        let erased = self.canon_edit[self.canon_edit_len];
                        if (lflag & ECHO) != 0 {
                            self.echo_erase_best_effort(erased);
                        }
                    }
                    consumed += 1;
                    continue;
                }

                if vkill != 0 && byte == vkill {
                    let prev_len = self.canon_edit_len;
                    self.canon_edit_len = 0;
                    if prev_len > 0 && (lflag & ECHO) != 0 {
                        if (lflag & ECHOK) != 0 {
                            let _ = self.push_output_byte(b'\n');
                        }
                    }
                    consumed += 1;
                    continue;
                }

                if veof != 0 && byte == veof {
                    if !self.commit_canon_edit() {
                        break;
                    }
                    committed_canon = true;
                    consumed += 1;
                    continue;
                }

                let is_line_end = byte == b'\n' || (veol != 0 && byte == veol);
                if is_line_end {
                    // Check room before mutating edit buffer so backpressure is clean.
                    if self.canon_chunks.is_full()
                        || self.slave_rx.available() < self.canon_edit_len + 1
                    {
                        break;
                    }
                    if self.canon_edit_len < self.canon_edit.len() {
                        self.canon_edit[self.canon_edit_len] = byte;
                        self.canon_edit_len += 1;
                    }
                    let committed = self.commit_canon_edit();
                    debug_assert!(committed);
                    committed_canon = true;
                    if (lflag & ECHO) != 0 || (byte == b'\n' && (lflag & ECHONL) != 0) {
                        self.echo_byte_best_effort(byte);
                    }
                    consumed += 1;
                    continue;
                }

                // Regular canonical character: auto-commit if `canon_edit` reached `max_uncommitted`.
                if self.canon_edit_len >= max_uncommitted {
                    if !self.commit_canon_edit() {
                        break;
                    }
                    committed_canon = true;
                }
                if self.slave_rx.available() <= self.canon_edit_len + 1 {
                    break;
                }
                self.canon_edit[self.canon_edit_len] = byte;
                self.canon_edit_len += 1;
                if (lflag & ECHO) != 0 {
                    self.echo_byte_best_effort(byte);
                }
                consumed += 1;
            } else {
                // Non-canonical (raw) mode: push directly into `slave_rx`.
                if !self.slave_rx.push(byte) {
                    break;
                }
                if (lflag & ECHO) != 0 {
                    self.echo_byte_best_effort(byte);
                }
                consumed += 1;
            }
        }

        if self.master_rx.len() != master_rx_before {
            echoed = true;
        }
        (
            consumed,
            pending_sigs,
            echoed,
            committed_canon,
            flushed_queues,
        )
    }

    /// Feed bytes written to the PTY slave through the `N_TTY` output path.
    /// Returns number of source bytes consumed.
    fn process_slave_output(&mut self, data: &[u8]) -> usize {
        let mut consumed = 0usize;
        for &byte in data {
            if !self.push_output_byte(byte) {
                break;
            }
            consumed += 1;
        }
        consumed
    }

    /// Claim bytes for a slave `read(2)` into `dst`.
    /// Returns `Some((count, consumed_chunk))` if data (or a canonical 0-byte EOF)
    /// is available, or `None` if no data is ready yet.
    fn claim_slave_read(&mut self, dst: &mut [u8]) -> Option<(usize, bool)> {
        if self.is_canon() {
            loop {
                let front = self.canon_chunks.front()?;
                if front == 0 {
                    let _ = self.canon_chunks.pop_front();
                    return Some((0, true));
                }
                let take = self.slave_rx.pop_into(dst, front as usize);
                if take == 0 {
                    // Defensive recovery: discard any stale positive chunk if `slave_rx` is empty.
                    let _ = self.canon_chunks.pop_front();
                    continue;
                }
                let popped = self.canon_chunks.consume_from_front(take as u16);
                return Some((take, popped));
            }
        } else {
            if self.slave_rx.is_empty() {
                return None;
            }
            Some((self.slave_rx.pop_into(dst, dst.len()), false))
        }
    }

    /// Roll back a claimed slave read on `copy_to_user` `EFAULT`, preserving
    /// `canon_chunks.total_bytes() == slave_rx.len()` even across concurrent
    /// writes, `TCSETS` mode switches, or `TCFLSH`.
    fn rollback_slave_read(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if self.is_canon() {
            if self.canon_chunks.is_full() {
                return;
            }
            let restored = self.slave_rx.push_front_slice(data);
            if restored > 0 {
                let ok = self.canon_chunks.push_front(restored as u16);
                debug_assert!(ok);
            }
        } else {
            let _ = self.slave_rx.push_front_slice(data);
        }
    }
}

// ============================================================================
// PtyState, PtyPair, PtyEndpoint, and Global Registry
// ============================================================================

struct PtyState {
    locked: bool,
    /// Only slave descriptions opened in this epoch can access the queues.
    hangup_epoch: u64,
    last_slave_id: u64,
    master_open_count: usize,
    slave_open_count: usize,
    slave_ever_opened: bool,
    session_sid: Option<ProcessId>,
    foreground: JobGroup,
    winsize: WinSize,
    owner_uid: u32,
    owner_gid: u32,
    mode: u16,
    discipline: NttyDiscipline,
    /// S7 per-UID + root-reserve PTY quota guard; taken on final close and
    /// dropped strictly outside `PtyPair::inner` and `PTY_REGISTRY` locks.
    quota: Option<LedgerGuard<'static>>,
}

/// Shared state for a single pseudo-terminal pair.
pub struct PtyPair {
    /// Global slot index in `PTY_REGISTRY` and `PTY_SESSION_ATTACH_EPOCHS` (`0..MAX_PTYS`).
    slot: u32,
    /// Owning `devpts` filesystem instance ID (`DevPtsFs::fs_id`, or `DEFAULT_DEVPTS_INSTANCE`).
    devpts_instance: u64,
    /// Keeps the owning `DevPtsFs` alive while any master/slave endpoint exists.
    _owner: Option<Arc<dyn core::any::Any + Send + Sync>>,
    /// Per-instance PTY number (`0..max_ptys`), reported by `TIOCGPTN` and `/dev/pts/<N>`.
    index: u32,
    generation: u64,
    inner: Mutex<PtyState>,
    master_rx_wait: net::WaitQueue,
    master_rx_seq: AtomicU64,
    master_tx_wait: net::WaitQueue,
    master_tx_seq: AtomicU64,
    slave_rx_wait: net::WaitQueue,
    slave_rx_seq: AtomicU64,
    slave_tx_wait: net::WaitQueue,
    slave_tx_seq: AtomicU64,
    /// Kept last so `PtyPair` buffers drop before heap admission is released.
    _heap_charge: HeapCharge,
}

impl PtyPair {
    #[inline]
    pub fn index(&self) -> u32 {
        self.index
    }

    #[inline]
    pub fn devpts_instance(&self) -> u64 {
        self.devpts_instance
    }

    pub fn owner(&self) -> Option<&Arc<dyn core::any::Any + Send + Sync>> {
        self._owner.as_ref()
    }

    /// Return the live `(uid, gid, mode)` metadata snapshot and whether at least
    /// one master descriptor is still open (so `O_PATH` slave inodes see live
    /// `chmod`/`chown` updates and `nlink = 0` after master close even after the
    /// registry slot is reclaimed).
    pub fn stat_snapshot(&self) -> (PtySlaveInfo, bool) {
        let st = self.inner.lock();
        (
            PtySlaveInfo {
                index: self.index,
                generation: self.generation,
                uid: st.owner_uid,
                gid: st.owner_gid,
                mode: st.mode,
            },
            st.master_open_count > 0,
        )
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    fn bump_seq(seq: &AtomicU64) {
        let _ = seq.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
            Some(v.wrapping_add(1))
        });
    }

    fn wake_master_rx(&self) {
        Self::bump_seq(&self.master_rx_seq);
        self.master_rx_wait.wake_all();
        wait_key::notify_wait_key(WaitKey::PtyMaster(self.generation));
    }

    fn wake_master_tx(&self) {
        Self::bump_seq(&self.master_tx_seq);
        self.master_tx_wait.wake_all();
        wait_key::notify_wait_key(WaitKey::PtyMaster(self.generation));
    }

    fn wake_slave_rx(&self) {
        Self::bump_seq(&self.slave_rx_seq);
        self.slave_rx_wait.wake_all();
        wait_key::notify_wait_key(WaitKey::PtySlave(self.generation));
    }

    fn wake_slave_tx(&self) {
        Self::bump_seq(&self.slave_tx_seq);
        self.slave_tx_wait.wake_all();
        wait_key::notify_wait_key(WaitKey::PtySlave(self.generation));
    }

    fn wake_all_endpoints(&self) {
        self.wake_master_rx();
        self.wake_master_tx();
        self.wake_slave_rx();
        self.wake_slave_tx();
    }

    /// Validate at the point of use, including after sleeps and usercopy.
    /// Holding the guard keeps vhangup from revoking this open mid-mutation.
    fn lock_endpoint(
        &self,
        ep: PtyEndpointRef,
    ) -> Result<spin::MutexGuard<'_, PtyState>, SyscallError> {
        let st = self.inner.lock();
        if ep.generation != self.generation
            || (!ep.is_master && ep.opened_hangup_epoch != st.hangup_epoch)
        {
            return Err(SyscallError::EIO);
        }
        Ok(st)
    }

    pub(crate) fn check_endpoint(&self, ep: PtyEndpointRef) -> Result<(), SyscallError> {
        self.lock_endpoint(ep).map(drop)
    }

    /// Non-consuming readiness snapshot for `poll`/`select`/`epoll`.
    fn poll_status(&self, ep: PtyEndpointRef) -> PollStatus {
        let Ok(st) = self.lock_endpoint(ep) else {
            return PollStatus {
                hup: true,
                ..Default::default()
            };
        };
        if ep.is_master {
            let slave_hup = st.slave_ever_opened && st.slave_open_count == 0;
            PollStatus {
                readable: !st.discipline.output_stopped && !st.discipline.master_rx.is_empty(),
                writable: !slave_hup && st.discipline.master_can_write(),
                hup: slave_hup,
                err: false,
                rdhup: false,
            }
        } else {
            let master_hup = st.master_open_count == 0;
            PollStatus {
                readable: (!st.discipline.master_output_stopped
                    && st.discipline.slave_has_readable())
                    || master_hup,
                writable: !master_hup && st.discipline.slave_can_write(),
                hup: master_hup,
                err: false,
                rdhup: false,
            }
        }
    }

    /// Query slave lock status (`TIOCGPTLCK`).
    pub fn is_locked(&self) -> bool {
        self.inner.lock().locked
    }

    /// Set slave lock status (`TIOCSPTLCK`).
    pub fn set_locked(&self, locked: bool) {
        self.inner.lock().locked = locked;
    }

    /// Serialize `struct termios` for `TCGETS` (36 bytes).
    pub fn get_termios_bytes(&self) -> [u8; TERMIOS_SIZE] {
        self.inner.lock().discipline.termios.to_bytes()
    }

    /// Serialize `struct termios2` for `TCGETS2` (44 bytes).
    pub fn get_termios2_bytes(&self) -> [u8; TERMIOS2_SIZE] {
        self.inner.lock().discipline.termios.to_termios2_bytes()
    }

    /// Update `struct termios` for `TCSETS`/`TCSETSW`/`TCSETSF` (36 bytes).
    pub fn set_termios_bytes(
        &self,
        ep: PtyEndpointRef,
        raw: &[u8; TERMIOS_SIZE],
        flush_input: bool,
    ) -> Result<(), SyscallError> {
        let mut parsed = ConsoleTermios::from_bytes(raw);
        {
            let mut st = self.lock_endpoint(ep)?;
            parsed.c_ispeed = st.discipline.termios.c_ispeed;
            parsed.c_ospeed = st.discipline.termios.c_ospeed;
            st.discipline.set_termios(parsed, flush_input);
        }
        self.wake_slave_rx();
        self.wake_slave_tx();
        self.wake_master_tx();
        Ok(())
    }

    /// Update `struct termios2` for `TCSETS2`/`TCSETSW2`/`TCSETSF2` (44 bytes).
    pub fn set_termios2_bytes(
        &self,
        ep: PtyEndpointRef,
        raw: &[u8; TERMIOS2_SIZE],
        flush_input: bool,
    ) -> Result<(), SyscallError> {
        let parsed = ConsoleTermios::from_termios2_bytes(raw);
        {
            let mut st = self.lock_endpoint(ep)?;
            st.discipline.set_termios(parsed, flush_input);
        }
        self.wake_slave_rx();
        self.wake_slave_tx();
        self.wake_master_tx();
        Ok(())
    }

    /// Flush input and/or output queues (`TCFLSH`).
    pub fn flush_queues(&self, ep: PtyEndpointRef, selector: u64) -> Result<(), SyscallError> {
        {
            let mut st = self.lock_endpoint(ep)?;
            match selector {
                TCIFLUSH => st.discipline.flush_input(),
                TCOFLUSH => st.discipline.flush_output(),
                TCIOFLUSH => {
                    st.discipline.flush_input();
                    st.discipline.flush_output();
                }
                _ => return Err(SyscallError::EINVAL),
            }
        }
        self.wake_all_endpoints();
        Ok(())
    }

    /// Query `struct winsize` (`TIOCGWINSZ`).
    pub fn get_winsize(&self) -> WinSize {
        self.inner.lock().winsize
    }

    /// Update `struct winsize` (`TIOCSWINSZ`). Delivers `SIGWINCH` to the
    /// foreground process group outside the lock if any window dimension changed.
    pub fn set_winsize(&self, ep: PtyEndpointRef, next: WinSize) -> Result<(), SyscallError> {
        let notify_job = {
            let mut st = self.lock_endpoint(ep)?;
            let changed = st.winsize != next;
            st.winsize = next;
            if changed {
                st.foreground
            } else {
                JobGroup::default()
            }
        };
        if notify_job.pgid != 0 {
            crate::tty::deliver_signal_to_job(notify_job, Signal::SIGWINCH);
        }
        Ok(())
    }

    /// Readable byte count for `FIONREAD`.
    pub fn readable_bytes(&self, ep: PtyEndpointRef) -> usize {
        let Ok(st) = self.lock_endpoint(ep) else {
            return 0;
        };
        if ep.is_master {
            if st.discipline.output_stopped {
                0
            } else {
                st.discipline.master_rx.len()
            }
        } else if st.discipline.master_output_stopped {
            0
        } else {
            st.discipline.slave_readable_bytes()
        }
    }

    /// Pending output queue byte count for `TIOCOUTQ`.
    ///
    /// Matches `drain_output`: bytes already visible in the peer's receive queue
    /// report 0 (Linux `pty_chars_in_buffer() == 0`), while output held back by
    /// `TCXONC(TCOOFF)` reports the queued byte count until `TCOON` resumes it.
    pub fn output_queue_bytes(&self, ep: PtyEndpointRef) -> usize {
        let Ok(st) = self.lock_endpoint(ep) else {
            return 0;
        };
        if ep.is_master {
            if st.discipline.master_output_stopped {
                st.discipline.slave_rx.len()
            } else {
                0
            }
        } else if st.discipline.output_stopped {
            st.discipline.master_rx.len()
        } else {
            0
        }
    }

    /// Query whether `TOSTOP` is currently enabled in this PTY's termios `c_lflag`.
    #[inline]
    pub fn has_tostop(&self) -> bool {
        (self.inner.lock().discipline.termios.c_lflag & TOSTOP) != 0
    }

    /// Snapshot `(output_stopped, input_stopped)` software flow-control state (`TCXONC`).
    #[inline]
    pub fn flow_state(&self) -> (bool, bool) {
        let st = self.inner.lock();
        (st.discipline.output_stopped, st.discipline.input_stopped)
    }

    /// Handle `TCXONC` software flow control (`TCOOFF`, `TCOON`, `TCIOFF`, `TCION`).
    ///
    /// For `TCIOFF`/`TCION`, when the corresponding `VSTOP`/`VSTART` control
    /// character is non-zero, transmit it to the peer endpoint's receive queue
    /// and wake peer readers (POSIX `tcflow(3)` / Linux `n_tty` `send_xchar`).
    pub fn flow_control(&self, ep: PtyEndpointRef, action: u64) -> Result<(), SyscallError> {
        let mut wake_master = false;
        let mut wake_master_tx = false;
        let mut wake_slave = false;
        {
            let mut st = self.lock_endpoint(ep)?;
            match action {
                TCOOFF => {
                    if ep.is_master {
                        st.discipline.master_output_stopped = true;
                    } else {
                        st.discipline.output_stopped = true;
                    }
                }
                TCOON => {
                    if ep.is_master {
                        st.discipline.master_output_stopped = false;
                        wake_master_tx = true;
                        wake_slave = true;
                    } else {
                        st.discipline.output_stopped = false;
                        wake_master = true;
                        wake_slave = true;
                    }
                }
                TCIOFF | TCION => {
                    let stop_input = action == TCIOFF;
                    let ch = st.discipline.termios.c_cc[if stop_input { VSTOP } else { VSTART }];
                    if ch != 0 {
                        if ep.is_master {
                            let is_canon = (st.discipline.termios.c_lflag & ICANON) != 0;
                            let can_enqueue = !st.discipline.slave_rx.is_full()
                                && (!is_canon || !st.discipline.canon_chunks.is_full());
                            if !can_enqueue || !st.discipline.slave_rx.push(ch) {
                                return Err(SyscallError::EAGAIN);
                            }
                            if is_canon {
                                let _ = st.discipline.canon_chunks.push_back(1);
                            }
                            wake_slave = true;
                        } else {
                            if !st.discipline.master_rx.push(ch) {
                                return Err(SyscallError::EAGAIN);
                            }
                            wake_master = true;
                        }
                    }
                    st.discipline.input_stopped = stop_input;
                    if !stop_input {
                        wake_slave = true;
                    }
                }
                _ => return Err(SyscallError::EINVAL),
            }
        }
        if wake_master {
            self.wake_master_rx();
        }
        if wake_master_tx {
            self.wake_master_tx();
        }
        if wake_slave {
            self.wake_slave_tx();
            self.wake_slave_rx();
        }
        Ok(())
    }

    /// Interruptible output drain for `TCSBRK` (`tcdrain(3)`).
    ///
    /// PTY writes synchronously deliver bytes into the peer's receive queue
    /// (`slave_rx` / `master_rx`), matching Linux `pty_chars_in_buffer() == 0`.
    /// Bytes already visible to the peer do not block `tcdrain()` (avoiding
    /// deadlocks with raw `VMIN > 1` peer reads); only output held back by
    /// `TCXONC(TCOOFF)` waits until resumed via `TCOON` or peer hangup.
    pub fn drain_output(&self, ep: PtyEndpointRef) -> Result<(), SyscallError> {
        loop {
            let (wait_epoch, seq, done) = if ep.is_master {
                let wait_epoch = self.master_tx_wait.wake_epoch();
                let seq = self.master_tx_seq.load(Ordering::SeqCst);
                let st = self.inner.lock();
                let done = !st.discipline.master_output_stopped
                    || st.discipline.slave_rx.is_empty()
                    || (st.slave_ever_opened && st.slave_open_count == 0);
                (wait_epoch, seq, done)
            } else {
                let wait_epoch = self.slave_tx_wait.wake_epoch();
                let seq = self.slave_tx_seq.load(Ordering::SeqCst);
                let st = self.lock_endpoint(ep)?;
                let done = !st.discipline.output_stopped
                    || st.discipline.master_rx.is_empty()
                    || st.master_open_count == 0;
                (wait_epoch, seq, done)
            };
            if done {
                return Ok(());
            }
            if let Some(pid) = crate::process::current_pid() {
                if crate::syscall::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }
            let cur_seq = if ep.is_master {
                self.master_tx_seq.load(Ordering::SeqCst)
            } else {
                self.slave_tx_seq.load(Ordering::SeqCst)
            };
            if cur_seq != seq {
                continue;
            }
            crate::reschedule_if_needed();
            let cur_seq = if ep.is_master {
                self.master_tx_seq.load(Ordering::SeqCst)
            } else {
                self.slave_tx_seq.load(Ordering::SeqCst)
            };
            if cur_seq != seq {
                continue;
            }
            let wait_q = if ep.is_master {
                &self.master_tx_wait
            } else {
                &self.slave_tx_wait
            };
            match wait_q.wait_since(wait_epoch, None) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => return Ok(()),
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => return Ok(()),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        }
    }

    /// Enforce POSIX background-process-group job control (`SIGTTIN` on read,
    /// `SIGTTOU` on write with `TOSTOP` or mutating ioctl) for this PTY slave.
    /// MUST be called with NO `PtyPair::inner` lock held.
    /// Enforce POSIX background job control (`SIGTTIN`/`SIGTTOU`) for reads or
    /// mutating ioctls on this PTY slave.
    pub fn check_slave_job_control(&self, is_read: bool) -> Result<(), SyscallError> {
        check_tty_job_control(is_read, self.generation, || self.inner.lock().foreground)
    }

    /// Enforce POSIX background write job control (`SIGTTOU` when `TOSTOP` is set),
    /// rechecking `TOSTOP` on every retry after `SIGCONT` resume.
    pub fn check_slave_write_job_control(&self) -> Result<(), SyscallError> {
        check_tty_job_control_with_guard(
            false,
            self.generation,
            || self.inner.lock().foreground,
            || self.has_tostop(),
        )
    }

    /// Controlling-terminal `TIOCSCTTY` attach on a PTY slave.
    /// Returns `Ok(Some(old_sid))` if an existing session was stolen so the caller
    /// can clear `old_sid`'s `ThreadGroup::ctty` outside the PTY lock.
    pub(crate) fn attach_session(
        &self,
        ep: PtyEndpointRef,
        job: JobGroup,
        steal: bool,
        is_privileged: bool,
    ) -> Result<Option<ProcessId>, SyscallError> {
        let sid = job.sid;
        let mut st = self.lock_endpoint(ep)?;
        if st.master_open_count == 0 {
            return Err(SyscallError::EIO);
        }
        match st.session_sid {
            None => {
                st.session_sid = Some(sid);
                st.foreground = job;
                set_pty_session_attach_epoch(self.slot, next_pty_attach_epoch());
                let _ =
                    ACTIVE_PTY_SESSIONS
                        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1));
                Ok(None)
            }
            Some(_) if st.foreground.same_session(job) => Ok(None),
            Some(old_sid) if steal && is_privileged => {
                st.session_sid = Some(sid);
                st.foreground = job;
                set_pty_session_attach_epoch(self.slot, next_pty_attach_epoch());
                Ok(Some(old_sid))
            }
            Some(_) => Err(SyscallError::EPERM),
        }
    }

    /// Auto-attach on first slave open without `O_NOCTTY` when the caller is a
    /// session leader with no controlling terminal and the PTY has no session.
    fn try_auto_attach_session(&self, ep: PtyEndpointRef, job: JobGroup) -> bool {
        let sid = job.sid;
        let Ok(mut st) = self.lock_endpoint(ep) else {
            return false;
        };
        if st.master_open_count == 0 {
            return false;
        }
        if st.session_sid.is_none() {
            st.session_sid = Some(sid);
            st.foreground = job;
            set_pty_session_attach_epoch(self.slot, next_pty_attach_epoch());
            let _ = ACTIVE_PTY_SESSIONS
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_add(1));
            true
        } else {
            false
        }
    }

    /// Detach controlling session (`TIOCNOTTY` or session leader exit).
    /// Returns former `fg_pgid` if the caller owned this PTY session.
    pub(crate) fn detach_session(&self, ep: PtyEndpointRef, owner: JobGroup) -> Option<JobGroup> {
        let mut st = self.lock_endpoint(ep).ok()?;
        if st.foreground.same_session(owner) {
            let old_fg = st.foreground;
            st.session_sid = None;
            st.foreground = JobGroup::default();
            set_pty_session_attach_epoch(self.slot, 0);
            let _ = ACTIVE_PTY_SESSIONS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                Some(v.saturating_sub(1))
            });
            return Some(old_fg);
        }
        None
    }

    /// Query controlling session ID (`TIOCGSID`).
    pub fn session_sid(&self) -> Option<ProcessId> {
        self.inner.lock().session_sid
    }

    /// Query foreground process group (`TIOCGPGRP`).
    pub fn fg_pgid(&self) -> (Option<ProcessId>, ProcessId) {
        let st = self.inner.lock();
        (st.session_sid, st.foreground.pgid)
    }

    /// Update foreground process group (`TIOCSPGRP`) for `expected_sid`.
    pub(crate) fn set_fg_pgid(
        &self,
        ep: PtyEndpointRef,
        caller: JobGroup,
        target: JobGroup,
    ) -> Result<(), SyscallError> {
        let mut st = self.lock_endpoint(ep)?;
        if !st.foreground.same_session(caller) {
            return Err(SyscallError::ENOTTY);
        }
        if !caller.same_session(target) {
            return Err(SyscallError::EPERM);
        }
        st.foreground = target;
        Ok(())
    }

    fn read_master_with_commit(
        &self,
        buf: &mut [u8],
        nonblock: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        loop {
            let wait_epoch = self.master_rx_wait.wake_epoch();
            let seq = self.master_rx_seq.load(Ordering::SeqCst);
            let outcome = {
                let mut st = self.inner.lock();
                let slave_closed = st.slave_ever_opened && st.slave_open_count == 0;
                if (!st.discipline.output_stopped || slave_closed)
                    && !st.discipline.master_rx.is_empty()
                {
                    let n = st.discipline.master_rx.pop_into(buf, buf.len());
                    Ok(Some((n, st.hangup_epoch)))
                } else if slave_closed {
                    // Linux: reading PTY master after all slave FDs closed returns EIO.
                    Err(SyscallError::EIO)
                } else {
                    Ok(None)
                }
            };

            match outcome {
                Err(err) => return Err(err),
                Ok(Some((n, epoch))) => {
                    if let Err(err) = commit(&buf[..n]) {
                        {
                            // A concurrent vhangup flushed both directions.
                            let mut st = self.inner.lock();
                            if st.hangup_epoch != epoch {
                                return Err(err);
                            }
                            let _ = st.discipline.master_rx.push_front_slice(&buf[..n]);
                        }
                        self.wake_master_rx();
                        return Err(err);
                    }
                    self.wake_slave_tx();
                    return Ok(n);
                }
                Ok(None) => {
                    if nonblock {
                        return Err(SyscallError::EAGAIN);
                    }
                    if let Some(pid) = crate::process::current_pid() {
                        if crate::syscall::should_interrupt_blocking_wait(pid) {
                            return Err(SyscallError::EINTR);
                        }
                    }
                    if self.master_rx_seq.load(Ordering::SeqCst) != seq {
                        continue;
                    }
                    crate::reschedule_if_needed();
                    if self.master_rx_seq.load(Ordering::SeqCst) != seq {
                        continue;
                    }
                    match self.master_rx_wait.wait_since(wait_epoch, None) {
                        net::WaitOutcome::Woken => continue,
                        net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                        net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                        net::WaitOutcome::Closed => return Err(SyscallError::EIO),
                        net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
                    }
                }
            }
        }
    }

    fn read_slave_with_commit(
        &self,
        ep: PtyEndpointRef,
        buf: &mut [u8],
        nonblock: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        let mut deadline_ms: Option<u64> = None;
        let mut last_raw_avail: usize = 0;

        loop {
            if self.check_endpoint(ep).is_err() {
                return Ok(0);
            }
            self.check_slave_job_control(true)?;
            let wait_epoch = self.slave_rx_wait.wake_epoch();
            let seq = self.slave_rx_seq.load(Ordering::SeqCst);
            let step = {
                let Ok(mut st) = self.lock_endpoint(ep) else {
                    return Ok(0);
                };
                let is_canon = st.discipline.is_canon();
                let vmin = st.discipline.termios.c_cc[VMIN] as usize;
                let vtime = st.discipline.termios.c_cc[VTIME] as u64;
                let master_closed = st.master_open_count == 0;
                let stopped = st.discipline.master_output_stopped && !master_closed;

                if stopped {
                    if !is_canon && !nonblock && vmin == 0 && vtime == 0 {
                        Ok(Some((0, false)))
                    } else if is_canon {
                        Ok(None)
                    } else {
                        Err((vmin, vtime, 0))
                    }
                } else if is_canon {
                    if let Some((n, consumed_chunk)) = st.discipline.claim_slave_read(buf) {
                        Ok(Some((n, consumed_chunk)))
                    } else if master_closed {
                        // EOF when master is closed and no buffered lines remain.
                        Ok(Some((0, false)))
                    } else {
                        Ok(None)
                    }
                } else {
                    let avail = st.discipline.slave_rx.len();
                    let min_needed = if master_closed || nonblock {
                        1
                    } else if vmin == 0 {
                        1
                    } else {
                        vmin.min(buf.len()).min(PTY_QUEUE_CAP)
                    };
                    if avail >= min_needed {
                        let n = st.discipline.slave_rx.pop_into(buf, buf.len());
                        Ok(Some((n, false)))
                    } else if master_closed {
                        // Drain any remaining bytes, or return 0 (EOF).
                        let n = st.discipline.slave_rx.pop_into(buf, buf.len());
                        Ok(Some((n, false)))
                    } else if nonblock {
                        Err((vmin, vtime, avail))
                    } else if vmin == 0 && vtime == 0 {
                        // POSIX raw polling read: return 0 immediately.
                        Ok(Some((0, false)))
                    } else if vmin > 0 && vtime > 0 && avail > 0 {
                        // Inter-byte timer expired after partial arrival: return buffered bytes.
                        if let Some(dl) = deadline_ms {
                            if avail == last_raw_avail && crate::current_timestamp_ms() >= dl {
                                let n = st.discipline.slave_rx.pop_into(buf, buf.len());
                                Ok(Some((n, false)))
                            } else {
                                Err((vmin, vtime, avail))
                            }
                        } else {
                            Err((vmin, vtime, avail))
                        }
                    } else {
                        Err((vmin, vtime, avail))
                    }
                }
            };

            match step {
                Ok(Some((n, consumed_chunk))) => {
                    if n > 0 {
                        if let Err(err) = commit(&buf[..n]) {
                            // vhangup may have flushed this claim during usercopy.
                            // Never restore old data into a new session's queue.
                            if let Ok(mut st) = self.lock_endpoint(ep) {
                                st.discipline.rollback_slave_read(&buf[..n]);
                            }
                            self.wake_slave_rx();
                            return Err(err);
                        }
                    }
                    if n > 0 || consumed_chunk {
                        self.wake_master_tx();
                    }
                    return Ok(n);
                }
                Ok(None) | Err(_) => {
                    if nonblock {
                        return Err(SyscallError::EAGAIN);
                    }
                    if let Some(pid) = crate::process::current_pid() {
                        if crate::syscall::should_interrupt_blocking_wait(pid) {
                            return Err(SyscallError::EINTR);
                        }
                    }
                    let timeout_ns = match step {
                        Err((0, vtime, _)) if vtime > 0 => {
                            last_raw_avail = 0;
                            let now = crate::current_timestamp_ms();
                            let dl = *deadline_ms.get_or_insert_with(|| {
                                now.saturating_add(vtime.saturating_mul(100))
                            });
                            if now >= dl {
                                return Ok(0);
                            }
                            Some(dl.saturating_sub(now).saturating_mul(1_000_000))
                        }
                        Err((vmin, vtime, avail)) if vmin > 0 && vtime > 0 && avail > 0 => {
                            let now = crate::current_timestamp_ms();
                            if avail != last_raw_avail || deadline_ms.is_none() {
                                last_raw_avail = avail;
                                deadline_ms = Some(now.saturating_add(vtime.saturating_mul(100)));
                            }
                            let dl = deadline_ms.unwrap_or(now);
                            if now >= dl {
                                crate::reschedule_if_needed();
                                continue;
                            }
                            Some(dl.saturating_sub(now).saturating_mul(1_000_000))
                        }
                        _ => {
                            // Reset any stale timer when canonical, VTIME==0, or buffer drained to 0.
                            deadline_ms = None;
                            last_raw_avail = 0;
                            None
                        }
                    };
                    if self.slave_rx_seq.load(Ordering::SeqCst) != seq {
                        continue;
                    }
                    crate::reschedule_if_needed();
                    if self.slave_rx_seq.load(Ordering::SeqCst) != seq {
                        continue;
                    }
                    match self.slave_rx_wait.wait_since(wait_epoch, timeout_ns) {
                        net::WaitOutcome::Woken => continue,
                        net::WaitOutcome::TimedOut => {
                            if let Err((vmin, vtime, avail)) = step {
                                if vmin > 0 && vtime > 0 && avail > 0 {
                                    // Re-enter loop so the expired inter-byte timer claims `avail`.
                                    continue;
                                }
                            }
                            if timeout_ns.is_some() {
                                return Ok(0);
                            }
                            return Err(SyscallError::EAGAIN);
                        }
                        net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                        net::WaitOutcome::Closed => return Ok(0),
                        net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
                    }
                }
            }
        }
    }

    fn write_master(&self, data: &[u8], nonblock: bool) -> Result<usize, SyscallError> {
        loop {
            let wait_epoch = self.master_tx_wait.wake_epoch();
            let seq = self.master_tx_seq.load(Ordering::SeqCst);
            let (
                consumed,
                pending_sigs,
                foreground,
                attach_epoch,
                echoed,
                committed_canon,
                flushed,
                slave_hup,
            ) = {
                let mut st = self.inner.lock();
                if st.slave_ever_opened && st.slave_open_count == 0 {
                    (
                        0,
                        PendingSignals::default(),
                        JobGroup::default(),
                        0,
                        false,
                        false,
                        false,
                        true,
                    )
                } else {
                    let (n, sigs, did_echo, did_commit, did_flush) =
                        st.discipline.process_master_input(data);
                    (
                        n,
                        sigs,
                        st.foreground,
                        pty_session_attach_epoch(self.slot as usize),
                        did_echo,
                        did_commit,
                        did_flush,
                        false,
                    )
                }
            };

            if slave_hup {
                return Err(SyscallError::EIO);
            }
            if echoed {
                self.wake_master_rx();
            }
            if flushed {
                self.wake_slave_tx();
                self.wake_master_tx();
            }
            if consumed > 0 || committed_canon {
                self.wake_slave_rx();
            }
            if consumed > 0 {
                pending_sigs.deliver(foreground, Some((self.slot as usize, attach_epoch)));
                return Ok(consumed);
            }

            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            if let Some(pid) = crate::process::current_pid() {
                if crate::syscall::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }
            if self.master_tx_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            crate::reschedule_if_needed();
            if self.master_tx_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            match self.master_tx_wait.wait_since(wait_epoch, None) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => return Err(SyscallError::EIO),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        }
    }

    fn write_slave(
        &self,
        ep: PtyEndpointRef,
        data: &[u8],
        nonblock: bool,
    ) -> Result<usize, SyscallError> {
        loop {
            let tostop = (self.lock_endpoint(ep)?.discipline.termios.c_lflag & TOSTOP) != 0;
            if data.is_empty() {
                return Ok(0);
            }
            if tostop {
                self.check_slave_write_job_control()?;
            }
            let wait_epoch = self.slave_tx_wait.wake_epoch();
            let seq = self.slave_tx_seq.load(Ordering::SeqCst);
            let (consumed, master_closed) = {
                let mut st = self.lock_endpoint(ep)?;
                if st.master_open_count == 0 {
                    (0, true)
                } else {
                    (st.discipline.process_slave_output(data), false)
                }
            };

            if master_closed {
                return Err(SyscallError::EIO);
            }
            if consumed > 0 {
                self.wake_master_rx();
                return Ok(consumed);
            }

            if nonblock {
                return Err(SyscallError::EAGAIN);
            }
            if let Some(pid) = crate::process::current_pid() {
                if crate::syscall::should_interrupt_blocking_wait(pid) {
                    return Err(SyscallError::EINTR);
                }
            }
            if self.slave_tx_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            crate::reschedule_if_needed();
            if self.slave_tx_seq.load(Ordering::SeqCst) != seq {
                continue;
            }
            match self.slave_tx_wait.wait_since(wait_epoch, None) {
                net::WaitOutcome::Woken => continue,
                net::WaitOutcome::TimedOut => return Err(SyscallError::EAGAIN),
                net::WaitOutcome::Interrupted => return Err(SyscallError::EINTR),
                net::WaitOutcome::Closed => return Err(SyscallError::EIO),
                net::WaitOutcome::NoProcess => return Err(SyscallError::ESRCH),
            }
        }
    }
}

/// Owned open-file-description endpoint for a PTY master or slave.
/// Stored in VFS `SharedFileOffsetInner` so `dup`/`fork` share one open-count
/// and closing the last FD for that description triggers `Drop`.
pub struct PtyEndpoint {
    pair: Arc<PtyPair>,
    is_master: bool,
    opened_hangup_epoch: u64,
    open_id: u64,
}

impl PtyEndpoint {
    #[inline]
    pub fn index(&self) -> u32 {
        self.pair.index
    }

    #[inline]
    pub fn devpts_instance(&self) -> u64 {
        self.pair.devpts_instance
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.pair.generation
    }

    #[inline]
    pub fn is_master(&self) -> bool {
        self.is_master
    }

    #[inline]
    pub fn endpoint_ref(&self) -> PtyEndpointRef {
        PtyEndpointRef {
            index: self.pair.index,
            generation: self.pair.generation,
            is_master: self.is_master,
            opened_hangup_epoch: self.opened_hangup_epoch,
            open_id: self.open_id,
        }
    }

    pub fn read_with_commit(
        &self,
        buf: &mut [u8],
        nonblock: bool,
        commit: &mut dyn FnMut(&[u8]) -> Result<(), SyscallError>,
    ) -> Result<usize, SyscallError> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.is_master {
            self.pair.read_master_with_commit(buf, nonblock, commit)
        } else {
            self.pair
                .read_slave_with_commit(self.endpoint_ref(), buf, nonblock, commit)
        }
    }

    pub fn write(&self, data: &[u8], nonblock: bool) -> Result<usize, SyscallError> {
        if !self.is_master {
            self.pair.write_slave(self.endpoint_ref(), data, nonblock)
        } else if data.is_empty() {
            Ok(0)
        } else {
            self.pair.write_master(data, nonblock)
        }
    }
}

impl Drop for PtyEndpoint {
    fn drop(&mut self) {
        let gen = self.pair.generation;
        let (reclaim_slot, detached_sid, hangup_job, released_quota) = {
            let mut st = self.pair.inner.lock();
            let mut detached_sid: Option<ProcessId> = None;
            let mut hup_job = JobGroup::default();
            if self.is_master {
                st.master_open_count = st.master_open_count.saturating_sub(1);
                if st.master_open_count == 0 {
                    // Unpause master->slave output so slave readers drain any
                    // queued bytes before observing EOF on master hangup.
                    st.discipline.master_output_stopped = false;
                    if let Some(sid) = st.session_sid.take() {
                        detached_sid = Some(sid);
                        hup_job = st.foreground;
                        st.foreground = JobGroup::default();
                        set_pty_session_attach_epoch(self.pair.slot, 0);
                        let _ = ACTIVE_PTY_SESSIONS.fetch_update(
                            Ordering::AcqRel,
                            Ordering::Acquire,
                            |v| Some(v.saturating_sub(1)),
                        );
                    }
                }
            } else {
                st.slave_open_count = st.slave_open_count.saturating_sub(1);
                if st.slave_open_count == 0 {
                    // Unpause slave->master output so master readers drain any
                    // queued bytes before observing EIO on final slave close.
                    st.discipline.output_stopped = false;
                }
            }
            let both_closed = st.master_open_count == 0 && st.slave_open_count == 0;
            // Defense-in-depth: never allow a reclaimed PTY to leave a session counter behind.
            let mut released_quota = None;
            if both_closed {
                released_quota = st.quota.take();
                if let Some(sid) = st.session_sid.take() {
                    set_pty_session_attach_epoch(self.pair.slot, 0);
                    if detached_sid.is_none() {
                        detached_sid = Some(sid);
                    }
                    st.foreground = JobGroup::default();
                    let _ = ACTIVE_PTY_SESSIONS.fetch_update(
                        Ordering::AcqRel,
                        Ordering::Acquire,
                        |v| Some(v.saturating_sub(1)),
                    );
                }
            }
            (both_closed, detached_sid, hup_job, released_quota)
        };

        // Another open on the same side may still be active. Only retire
        // this description's watches, after releasing the pair lock.
        crate::epoll::detach_watches_for_pty(self.endpoint_ref());
        self.pair.wake_all_endpoints();

        if reclaim_slot {
            let idx = self.pair.slot as usize;
            let removed = {
                let mut reg = PTY_REGISTRY.lock();
                if let Some(slot) = reg.get_mut(idx) {
                    let should_remove = slot.as_ref().is_some_and(|arc| {
                        arc.generation == gen && {
                            let st = arc.inner.lock();
                            st.master_open_count == 0 && st.slave_open_count == 0
                        }
                    });
                    if should_remove {
                        slot.take()
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            drop(removed);
            drop(released_quota);
        } else {
            drop(released_quota);
        }

        if let Some(sid) = detached_sid {
            crate::process::clear_session_ctty(sid, gen);
        }
        if hangup_job.pgid != 0 {
            crate::tty::deliver_signal_to_job(hangup_job, Signal::SIGHUP);
            crate::tty::deliver_signal_to_job(hangup_job, Signal::SIGCONT);
        }
    }
}

// ============================================================================
// Global Bounded PTY Registry
// ============================================================================

const NONE_PTY: Option<Arc<PtyPair>> = None;

static PTY_REGISTRY: Mutex<[Option<Arc<PtyPair>>; MAX_PTYS]> = Mutex::new([NONE_PTY; MAX_PTYS]);
/// Per-PTY lock-free session attachment epoch. Cleared to `0` on detach,
/// hangup, or master close, and bumped to a fresh non-reusable ID on every
/// session attach/steal so concurrent PTY `SIGTSTP` cannot overtake hangup.
static PTY_SESSION_ATTACH_EPOCHS: [AtomicU64; MAX_PTYS] = [const { AtomicU64::new(0) }; MAX_PTYS];
static NEXT_PTY_ATTACH_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_pty_attach_epoch() -> u64 {
    NEXT_PTY_ATTACH_EPOCH
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_add(1)
        })
        .expect("NEXT_PTY_ATTACH_EPOCH overflow")
}

#[inline]
pub(crate) fn pty_session_attach_epoch(pty_id: usize) -> u64 {
    PTY_SESSION_ATTACH_EPOCHS
        .get(pty_id)
        .map_or(0, |slot| slot.load(Ordering::Acquire))
}

#[inline]
fn set_pty_session_attach_epoch(pty_id: u32, epoch: u64) {
    if let Some(slot) = PTY_SESSION_ATTACH_EPOCHS.get(pty_id as usize) {
        slot.store(epoch, Ordering::Release);
    }
}

/// Monotonic PTY generation IDs start at `2` so `ThreadGroup::ctty` can encode
/// `0 = none`, `1 = console`, and `>= 2 = PTY generation` without collisions.
static NEXT_PTY_GENERATION: AtomicU64 = AtomicU64::new(2);

/// Lock-free count of PTYs currently bound to a controlling session so routine
/// process exits skip scanning `PTY_REGISTRY`.
static ACTIVE_PTY_SESSIONS: AtomicUsize = AtomicUsize::new(0);

fn pty_pair_heap_charge_bytes() -> Result<usize, SyscallError> {
    let arc_bytes = arc_charge_bytes::<PtyPair>().map_err(|_| SyscallError::ENOMEM)?;
    let buf_bytes = vec_charge_bytes::<u8>(PTY_QUEUE_CAP).map_err(|_| SyscallError::ENOMEM)?;
    let three_bufs = buf_bytes.checked_mul(3).ok_or(SyscallError::ENOMEM)?;
    arc_bytes
        .checked_add(three_bufs)
        .ok_or(SyscallError::ENOMEM)
}

/// Shared S7 ledger for PTY pair quotas (effective host UID, 1/4 per-UID share,
/// `PTY_ROOT_RESERVE` reserved exclusively for initial-`user_ns` host root;
/// #442 `kc-events-tty-5`).
static PTY_LEDGER: ResourceLedger = ResourceLedger::new(ResourceClass::PtyPair, HeapClass::Vfs);

const PTY_QUOTA_POLICY: QuotaPolicy = QuotaPolicy::global_with_root_reserve(
    MAX_PTYS as u64,
    PTY_ROOT_RESERVE as u64,
    PTY_MAX_PER_UID as u64,
);

#[inline]
fn map_pty_ledger_err(err: LedgerError) -> SyscallError {
    match err {
        LedgerError::OutOfMemory => SyscallError::ENOMEM,
        _ => SyscallError::ENOSPC,
    }
}

/// Allocate a new PTY pair scoped to a specific `devpts` instance and options.
pub fn allocate_pty_with_options(opts: PtyAllocOptions) -> Result<PtyEndpoint, SyscallError> {
    allocate_pty_with_options_for_principal(
        opts,
        crate::resource_owner::current_effective_host_principal(),
    )
}

fn allocate_pty_with_options_for_principal(
    opts: PtyAllocOptions,
    principal: ResourcePrincipal,
) -> Result<PtyEndpoint, SyscallError> {
    allocate_pty_with_options_and_policy(opts, principal, PTY_QUOTA_POLICY)
}

fn allocate_pty_with_options_and_policy(
    opts: PtyAllocOptions,
    principal: ResourcePrincipal,
    policy: QuotaPolicy,
) -> Result<PtyEndpoint, SyscallError> {
    let effective_max = opts.max_ptys.min(MAX_PTYS);
    if effective_max == 0 {
        return Err(SyscallError::ENOSPC);
    }

    // Reserve S7 per-UID + root-reserve quota strictly outside `PTY_REGISTRY`.
    let quota = PTY_LEDGER
        .try_reserve(principal, 1, policy)
        .map_err(map_pty_ledger_err)?;

    let generation = NEXT_PTY_GENERATION
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_add(1))
        .map_err(|_| SyscallError::ENOSPC)?;

    let charge_bytes = pty_pair_heap_charge_bytes()?;
    let reservation =
        try_reserve_heap(HeapClass::Vfs, charge_bytes).map_err(|_| SyscallError::ENOMEM)?;
    let discipline = NttyDiscipline::try_new()?;
    let heap_charge = reservation.commit().map_err(|_| SyscallError::ENOMEM)?;

    let state = PtyState {
        locked: true,
        hangup_epoch: 0,
        last_slave_id: 0,
        master_open_count: 1,
        slave_open_count: 0,
        slave_ever_opened: false,
        session_sid: None,
        foreground: JobGroup::default(),
        winsize: WinSize::DEFAULT,
        owner_uid: opts.owner_uid,
        owner_gid: opts.owner_gid,
        mode: opts.mode & 0o7777,
        discipline,
        quota: Some(quota),
    };

    // Reserve both a global registry slot and the lowest unused per-instance index.
    let mut reg = PTY_REGISTRY.lock();
    let free_slot = reg
        .iter()
        .position(Option::is_none)
        .ok_or(SyscallError::ENOSPC)?;

    let mut used_indices = [0u64; MAX_PTYS.div_ceil(64)];
    for slot in reg.iter().flatten() {
        if slot.devpts_instance == opts.devpts_instance {
            let idx = slot.index as usize;
            if idx < MAX_PTYS {
                used_indices[idx / 64] |= 1u64 << (idx % 64);
            }
        }
    }

    let mut pts_index = None;
    for candidate in 0..effective_max {
        if (used_indices[candidate / 64] & (1u64 << (candidate % 64))) == 0 {
            pts_index = Some(candidate as u32);
            break;
        }
    }
    let pts_index = pts_index.ok_or(SyscallError::ENOSPC)?;

    let pair = Arc::try_new(PtyPair {
        slot: free_slot as u32,
        devpts_instance: opts.devpts_instance,
        _owner: opts.owner,
        index: pts_index,
        generation,
        inner: Mutex::new(state),
        master_rx_wait: net::WaitQueue::new(HeapClass::Vfs),
        master_rx_seq: AtomicU64::new(0),
        master_tx_wait: net::WaitQueue::new(HeapClass::Vfs),
        master_tx_seq: AtomicU64::new(0),
        slave_rx_wait: net::WaitQueue::new(HeapClass::Vfs),
        slave_rx_seq: AtomicU64::new(0),
        slave_tx_wait: net::WaitQueue::new(HeapClass::Vfs),
        slave_tx_seq: AtomicU64::new(0),
        _heap_charge: heap_charge,
    })
    .map_err(|_| SyscallError::ENOMEM)?;

    reg[free_slot] = Some(Arc::clone(&pair));
    drop(reg);

    Ok(PtyEndpoint {
        pair,
        is_master: true,
        opened_hangup_epoch: 0,
        open_id: 0,
    })
}

/// Allocate a new PTY pair on the default instance (legacy/test entrypoint).
pub fn allocate_pty(owner_uid: u32, owner_gid: u32) -> Result<PtyEndpoint, SyscallError> {
    allocate_pty_with_options(PtyAllocOptions {
        devpts_instance: DEFAULT_DEVPTS_INSTANCE,
        owner_uid,
        owner_gid,
        mode: 0o600,
        max_ptys: MAX_PTYS,
        owner: None,
    })
}

/// Open the slave endpoint for `<devpts_instance>/<index>`, verifying instance
/// ownership, generation match, live master, and unlocked state (`TIOCSPTLCK(0)`).
pub fn open_slave_in_instance(
    devpts_instance: u64,
    index: u32,
    expected_generation: u64,
) -> Result<PtyEndpoint, SyscallError> {
    let pair = {
        let reg = PTY_REGISTRY.lock();
        reg.iter()
            .flatten()
            .find(|arc| {
                arc.generation == expected_generation
                    && arc.devpts_instance == devpts_instance
                    && arc.index == index
            })
            .cloned()
            .ok_or(SyscallError::EIO)?
    };

    open_slave_on_pair(pair, None)
}

fn open_slave_on_pair(
    pair: Arc<PtyPair>,
    caller_sid: Option<ProcessId>,
) -> Result<PtyEndpoint, SyscallError> {
    let (opened_hangup_epoch, open_id) = {
        let mut st = pair.inner.lock();
        if caller_sid.is_some() && st.session_sid != caller_sid {
            return Err(SyscallError::ENXIO);
        }
        if st.master_open_count == 0 || st.locked {
            return Err(SyscallError::EIO);
        }
        let open_id = st
            .last_slave_id
            .checked_add(1)
            .ok_or(SyscallError::EMFILE)?;
        st.slave_open_count = st
            .slave_open_count
            .checked_add(1)
            .ok_or(SyscallError::EMFILE)?;
        st.last_slave_id = open_id;
        st.slave_ever_opened = true;
        (st.hangup_epoch, open_id)
    };

    pair.wake_master_tx();
    Ok(PtyEndpoint {
        pair,
        is_master: false,
        opened_hangup_epoch,
        open_id,
    })
}

/// Open the slave endpoint on the default instance (legacy/test entrypoint).
pub fn open_slave(index: u32, expected_generation: u64) -> Result<PtyEndpoint, SyscallError> {
    open_slave_in_instance(DEFAULT_DEVPTS_INSTANCE, index, expected_generation)
}

/// Open the slave endpoint for a process's controlling PTY (`/dev/tty`),
/// verifying that `caller_sid` still owns this PTY session.
pub fn open_slave_by_generation(
    generation: u64,
    caller_sid: ProcessId,
) -> Result<PtyEndpoint, SyscallError> {
    let pair = get_pty_by_generation(generation).ok_or(SyscallError::ENXIO)?;
    open_slave_on_pair(pair, Some(caller_sid))
}

/// Look up a live `PtyPair` by its unique generation ID.
pub fn get_pty_by_generation(generation: u64) -> Option<Arc<PtyPair>> {
    if generation < 2 {
        return None;
    }
    let reg = PTY_REGISTRY.lock();
    for slot in reg.iter().flatten() {
        if slot.generation == generation {
            return Some(Arc::clone(slot));
        }
    }
    None
}

/// Atomically acquire the live `Arc<PtyPair>` and metadata for `<devpts_instance>/<index>`
/// under a single active-master check (`master_open_count > 0`), preventing any race
/// between directory lookup and pair retention on `O_PATH` slave opens.
pub fn lookup_active_pty_pair_in_instance(
    devpts_instance: u64,
    index: u32,
) -> Option<(Arc<PtyPair>, PtySlaveInfo)> {
    let pair = {
        let reg = PTY_REGISTRY.lock();
        reg.iter()
            .flatten()
            .find(|arc| arc.devpts_instance == devpts_instance && arc.index == index)
            .cloned()?
    };
    let st = pair.inner.lock();
    if st.master_open_count == 0 {
        return None;
    }
    let info = PtySlaveInfo {
        index: pair.index,
        generation: pair.generation,
        uid: st.owner_uid,
        gid: st.owner_gid,
        mode: st.mode,
    };
    drop(st);
    Some((pair, info))
}

/// Look up live `devpts` directory metadata for `<devpts_instance>/<index>`.
/// Matches Linux `devpts_pty_kill()`: once the last master descriptor closes
/// (`master_open_count == 0`), the directory entry disappears immediately even
/// if an already-open slave descriptor survives.
pub fn lookup_active_pty_in_instance(devpts_instance: u64, index: u32) -> Option<PtySlaveInfo> {
    lookup_active_pty_pair_in_instance(devpts_instance, index).map(|(_, info)| info)
}

/// Look up slave metadata for an open inode by `(devpts_instance, index, expected_generation)`,
/// returning `(info, master_open)` so `fstat(slave_fd)` still sees the real owner/mode with
/// `nlink = 0` after the last master descriptor closes.
pub fn lookup_pty_stat_in_instance(
    devpts_instance: u64,
    index: u32,
    expected_generation: u64,
) -> Option<(PtySlaveInfo, bool)> {
    let pair = {
        let reg = PTY_REGISTRY.lock();
        reg.iter()
            .flatten()
            .find(|arc| {
                arc.generation == expected_generation
                    && arc.devpts_instance == devpts_instance
                    && arc.index == index
            })
            .cloned()?
    };
    let st = pair.inner.lock();
    if st.master_open_count == 0 && st.slave_open_count == 0 {
        return None;
    }
    Some((
        PtySlaveInfo {
            index: pair.index,
            generation: pair.generation,
            uid: st.owner_uid,
            gid: st.owner_gid,
            mode: st.mode,
        },
        st.master_open_count > 0,
    ))
}

/// Look up live `devpts` metadata on the default instance (legacy/test entrypoint).
pub fn lookup_active_pty(index: u32) -> Option<PtySlaveInfo> {
    lookup_active_pty_in_instance(DEFAULT_DEVPTS_INSTANCE, index)
}

/// Update ownership and/or permission mode on a live PTY slave node in `devpts_instance`.
pub fn set_slave_attrs_in_instance(
    devpts_instance: u64,
    index: u32,
    expected_generation: u64,
    mode: Option<u16>,
    uid: Option<u32>,
    gid: Option<u32>,
    clear_setid: bool,
) -> Result<(), SyscallError> {
    let pair = {
        let reg = PTY_REGISTRY.lock();
        reg.iter()
            .flatten()
            .find(|arc| {
                arc.generation == expected_generation
                    && arc.devpts_instance == devpts_instance
                    && arc.index == index
            })
            .cloned()
            .ok_or(SyscallError::ENXIO)?
    };
    let mut st = pair.inner.lock();
    if st.master_open_count == 0 && st.slave_open_count == 0 {
        return Err(SyscallError::ENXIO);
    }
    if let Some(m) = mode {
        st.mode = m & 0o7777;
    }
    if let Some(u) = uid {
        st.owner_uid = u;
    }
    if let Some(g) = gid {
        st.owner_gid = g;
    }
    if clear_setid && (uid.is_some() || gid.is_some()) {
        st.mode &= !0o6000;
    }
    Ok(())
}

/// Update ownership and/or permission mode on a live PTY slave node on the default instance.
pub fn set_slave_attrs(
    index: u32,
    expected_generation: u64,
    mode: Option<u16>,
    uid: Option<u32>,
    gid: Option<u32>,
    clear_setid: bool,
) -> Result<(), SyscallError> {
    set_slave_attrs_in_instance(
        DEFAULT_DEVPTS_INSTANCE,
        index,
        expected_generation,
        mode,
        uid,
        gid,
        clear_setid,
    )
}

/// Allocation-free O(1)-stack lookup of the `offset`-th active PTY index (in
/// ascending index order) within `devpts_instance` for `devpts` `readdir`.
pub fn nth_active_pty_in_instance(devpts_instance: u64, offset: usize) -> Option<u32> {
    let mut present = [0u64; MAX_PTYS.div_ceil(64)];
    {
        let reg = PTY_REGISTRY.lock();
        for slot in reg.iter().flatten() {
            if slot.devpts_instance == devpts_instance && slot.inner.lock().master_open_count > 0 {
                let idx = slot.index as usize;
                if idx < MAX_PTYS {
                    present[idx / 64] |= 1u64 << (idx % 64);
                }
            }
        }
    }
    let mut remaining = offset;
    for (word_idx, &word) in present.iter().enumerate() {
        let count = word.count_ones() as usize;
        if remaining < count {
            let mut bits = word;
            for _ in 0..remaining {
                bits &= bits - 1;
            }
            let bit = bits.trailing_zeros() as usize;
            return Some((word_idx * 64 + bit) as u32);
        }
        remaining -= count;
    }
    None
}

/// Allocation-free O(1)-stack lookup of the `offset`-th active PTY index on the default instance.
pub fn nth_active_pty(offset: usize) -> Option<u32> {
    nth_active_pty_in_instance(DEFAULT_DEVPTS_INSTANCE, offset)
}

/// Allocation-free snapshot of active PTY indices on the default instance into caller-provided buffer.
pub fn list_active_ptys(out: &mut [u32]) -> usize {
    let reg = PTY_REGISTRY.lock();
    let mut count = 0usize;
    for slot in reg.iter().flatten() {
        if slot.devpts_instance != DEFAULT_DEVPTS_INSTANCE
            || slot.inner.lock().master_open_count == 0
        {
            continue;
        }
        if count < out.len() {
            out[count] = slot.index;
            count += 1;
        } else {
            break;
        }
    }
    count
}

/// Auto-attach a newly published PTY slave FD as the caller's controlling terminal
/// when opened without `O_NOCTTY` by a session leader with no existing ctty.
/// Uses atomic CAS on `ThreadGroup::ctty` to prevent multi-thread double-attachment.
pub(crate) fn maybe_auto_attach_ctty_by_ref(ep: PtyEndpointRef) {
    if ep.is_master {
        return;
    }
    let Some(pair) = get_pty_by_generation(ep.generation) else {
        return;
    };
    let Some(pid) = crate::process::current_pid() else {
        return;
    };
    let Some(proc_arc) = crate::process::get_process(pid) else {
        return;
    };
    let (tgid, sid, job, has_ctty) = {
        let p = proc_arc.lock();
        (
            p.tgid,
            p.thread_group.sid(),
            p.thread_group.job(),
            p.thread_group.has_ctty(),
        )
    };
    if tgid != sid || has_ctty {
        return;
    }
    if pair.try_auto_attach_session(ep, job) {
        if let Err(existing) = proc_arc
            .lock()
            .thread_group
            .try_claim_ctty_pty(ep.generation)
        {
            // Only detach if a sibling thread bound a DIFFERENT controlling terminal.
            if existing != ep.generation {
                let _ = pair.detach_session(ep, job);
            }
        }
    }
}

/// Release any PTY controlling-terminal ownership held by exiting session leader `sid`.
/// Clears `ThreadGroup::ctty` on remaining session members and sends `SIGHUP` + `SIGCONT`
/// to the former foreground process group strictly outside all PTY locks.
pub(crate) fn release_session_ctty(owner: JobGroup) {
    let sid = owner.sid;
    if ACTIVE_PTY_SESSIONS.load(Ordering::Acquire) == 0 {
        return;
    }
    const BATCH: usize = 32;
    let mut cursor = 0usize;
    while cursor < MAX_PTYS {
        let mut pairs: [Option<Arc<PtyPair>>; BATCH] = [NONE_PTY; BATCH];
        let mut count = 0usize;
        {
            let reg = PTY_REGISTRY.lock();
            while cursor < MAX_PTYS && count < BATCH {
                if let Some(slot) = &reg[cursor] {
                    pairs[count] = Some(Arc::clone(slot));
                    count += 1;
                }
                cursor += 1;
            }
        }
        for slot in &mut pairs[..count] {
            if let Some(pair) = slot.take() {
                let gen = pair.generation;
                let (was_owner, old_fg) = {
                    let mut st = pair.inner.lock();
                    if st.foreground.same_session(owner) {
                        let fg = st.foreground;
                        st.session_sid = None;
                        st.foreground = JobGroup::default();
                        set_pty_session_attach_epoch(pair.slot, 0);
                        let _ = ACTIVE_PTY_SESSIONS.fetch_update(
                            Ordering::AcqRel,
                            Ordering::Acquire,
                            |v| Some(v.saturating_sub(1)),
                        );
                        (true, fg)
                    } else {
                        (false, JobGroup::default())
                    }
                };
                if was_owner {
                    crate::process::clear_session_ctty(sid, gen);
                    if old_fg.pgid != 0 {
                        crate::tty::deliver_signal_to_job(old_fg, Signal::SIGHUP);
                        crate::tty::deliver_signal_to_job(old_fg, Signal::SIGCONT);
                    }
                }
            }
        }
    }
}

/// Simulate a hangup (`vhangup(2)`) on any PTY controlling terminal owned by `sid`.
/// Revokes existing slave descriptions (their reads return EOF, writes return
/// `EIO`, and `poll`/`epoll` report `POLLHUP`), flushes queues, wakes waiters,
/// detaches the controlling session, and sends `SIGHUP` + `SIGCONT` to the former
/// foreground process group strictly outside PTY locks.
pub(crate) fn vhangup_session_ctty(owner: JobGroup) -> bool {
    let sid = owner.sid;
    if ACTIVE_PTY_SESSIONS.load(Ordering::Acquire) == 0 {
        return false;
    }
    const BATCH: usize = 32;
    let mut cursor = 0usize;
    let mut hung_any = false;
    while cursor < MAX_PTYS {
        let mut pairs: [Option<Arc<PtyPair>>; BATCH] = [NONE_PTY; BATCH];
        let mut count = 0usize;
        {
            let reg = PTY_REGISTRY.lock();
            while cursor < MAX_PTYS && count < BATCH {
                if let Some(slot) = &reg[cursor] {
                    pairs[count] = Some(Arc::clone(slot));
                    count += 1;
                }
                cursor += 1;
            }
        }
        for slot in &mut pairs[..count] {
            if let Some(pair) = slot.take() {
                let gen = pair.generation;
                let (was_owner, old_fg) = {
                    let mut st = pair.inner.lock();
                    if st.foreground.same_session(owner) {
                        let fg = st.foreground;
                        st.hangup_epoch = st.hangup_epoch.wrapping_add(1);
                        st.session_sid = None;
                        st.foreground = JobGroup::default();
                        set_pty_session_attach_epoch(pair.slot, 0);
                        st.discipline.flush_input();
                        st.discipline.flush_output();
                        // Clear the revoked slave generation's software flow-control
                        // stops so a reopened slave does not inherit stale `TCOOFF`/
                        // `TCIOFF`. Preserve `master_output_stopped` while the
                        // master FD stays open.
                        st.discipline.output_stopped = false;
                        st.discipline.input_stopped = false;
                        let _ = ACTIVE_PTY_SESSIONS.fetch_update(
                            Ordering::AcqRel,
                            Ordering::Acquire,
                            |v| Some(v.saturating_sub(1)),
                        );
                        (true, fg)
                    } else {
                        (false, JobGroup::default())
                    }
                };
                if was_owner {
                    hung_any = true;
                    pair.wake_all_endpoints();
                    crate::process::clear_session_ctty(sid, gen);
                    if old_fg.pgid != 0 {
                        crate::tty::deliver_signal_to_job(old_fg, Signal::SIGHUP);
                        crate::tty::deliver_signal_to_job(old_fg, Signal::SIGCONT);
                    }
                }
            }
        }
    }
    hung_any
}

/// POSIX TTY job-control check (IEEE Std 1003.1 §11.1.4) for background
/// process groups performing `read` (`SIGTTIN`), `write` (when `TOSTOP`), or
/// terminal-mutating `ioctl` (`SIGTTOU`).
///
/// Lock discipline: MUST be called with NO `PtyPair::inner` or `CONSOLE_TTY`
/// lock held. Acquires only `current_process.lock()` briefly, drops it, then
/// optionally checks `is_orphaned_pgrp` / calls `deliver_signal_to_job`.
pub(crate) fn check_tty_job_control<F>(
    is_read: bool,
    tty_ctty_id: u64,
    fetch_owner: F,
) -> Result<(), SyscallError>
where
    F: FnMut() -> JobGroup,
{
    check_tty_job_control_with_guard(is_read, tty_ctty_id, fetch_owner, || true)
}

/// Core POSIX job-control enforcement loop that rechecks `still_enforced()` on
/// every retry (so background writes resumed via `SIGCONT` after `TOSTOP` was
/// cleared proceed immediately instead of re-stopping).
pub(crate) fn check_tty_job_control_with_guard<F, G>(
    is_read: bool,
    tty_ctty_id: u64,
    mut fetch_owner: F,
    mut still_enforced: G,
) -> Result<(), SyscallError>
where
    F: FnMut() -> JobGroup,
    G: FnMut() -> bool,
{
    loop {
        if !still_enforced() {
            return Ok(());
        }
        let Some(pid) = crate::process::current_pid() else {
            return Ok(());
        };
        let Some(proc_arc) = crate::process::get_process(pid) else {
            return Ok(());
        };
        let foreground = fetch_owner();
        let sig = if is_read {
            Signal::SIGTTIN
        } else {
            Signal::SIGTTOU
        };
        let (job, is_ctty, ignored_or_blocked, is_caught) = {
            let proc = proc_arc.lock();
            let ctty_raw = proc.thread_group.ctty_raw();
            let job = proc.thread_group.job();
            let action = proc.sigactions.get((sig.as_u8() - 1) as usize);
            let ignored = action.handler == crate::signal::SIG_IGN;
            let caught = action.handler != crate::signal::SIG_DFL
                && action.handler != crate::signal::SIG_IGN;
            let blocked = (proc.blocked & sig.bit()) != 0;
            (job, ctty_raw == tty_ctty_id, ignored || blocked, caught)
        };
        if !is_ctty || !foreground.same_session(job) || job == foreground {
            return Ok(());
        }
        if is_read {
            if ignored_or_blocked || crate::process::is_orphaned_pgrp(job) {
                return Err(SyscallError::EIO);
            }
        } else {
            // POSIX: SIGTTOU ignored or blocked allows background write/ioctl.
            if ignored_or_blocked {
                return Ok(());
            }
            if crate::process::is_orphaned_pgrp(job) {
                return Err(SyscallError::EIO);
            }
        }
        crate::tty::deliver_signal_to_job(job, sig);
        // If another thread in our group was selected to apply the job-control
        // stop and marked us `stopped`, park here with `defer_fatal = true` so
        // SIGKILL still unwinds the caller's cloned FileHandle before exit.
        let (stop_gen, caught_now) = {
            let proc = proc_arc.lock();
            let act = proc.sigactions.get((sig.as_u8() - 1) as usize);
            let caught_now =
                act.handler != crate::signal::SIG_DFL && act.handler != crate::signal::SIG_IGN;
            let stop_gen = if proc.stopped && !proc.pending_kill.load(Ordering::Acquire) {
                Some(proc.generation)
            } else {
                None
            };
            (stop_gen, caught_now)
        };
        if let Some(gen) = stop_gen {
            #[cfg(target_os = "none")]
            crate::process::wait_for_job_control_resume_opts(pid, gen, true);
            #[cfg(not(target_os = "none"))]
            let _ = gen;
        }
        // Unwind with EINTR when a signal is pending/fatal OR when SIGTTIN/SIGTTOU
        // is handled (another thread may have claimed `shared_chosen` without
        // stopping the group, so retrying in-kernel would spin and rebroadcast).
        if is_caught || caught_now || crate::syscall::should_interrupt_blocking_wait(pid) {
            return Err(SyscallError::EINTR);
        }
        #[cfg(not(target_os = "none"))]
        {
            return Err(SyscallError::EINTR);
        }
    }
}

/// Convenience wrapper enforcing POSIX job control on the console controlling terminal
/// (reads and mutating ioctls).
pub fn check_console_job_control(is_read: bool) -> Result<(), SyscallError> {
    check_tty_job_control(
        is_read,
        crate::process::ThreadGroup::CTTY_CONSOLE,
        crate::process::console_tty_owner,
    )
}

/// Convenience wrapper enforcing POSIX background write job control (`SIGTTOU`
/// gated by `TOSTOP`) on the console controlling terminal, rechecking `TOSTOP`
/// on every retry after `SIGCONT` resume.
pub fn check_console_write_job_control() -> Result<(), SyscallError> {
    check_tty_job_control_with_guard(
        false,
        crate::process::ThreadGroup::CTTY_CONSOLE,
        crate::process::console_tty_owner,
        crate::tty::has_tostop,
    )
}

/// Non-blocking check returning `true` iff writing to the console currently
/// requires background `SIGTTOU` job-control enforcement (`TOSTOP` enabled,
/// console is caller's controlling terminal, caller is in a background process
/// group, and `SIGTTOU` is neither blocked nor ignored). Safe to call inside a
/// transactional pipe read callback so the caller can abort with zero bytes
/// consumed and run `check_console_job_control(false)` outside transfer locks.
pub fn console_write_needs_job_control() -> bool {
    if !crate::tty::has_tostop() {
        return false;
    }
    let Some(pid) = crate::process::current_pid() else {
        return false;
    };
    let Some(proc_arc) = crate::process::get_process(pid) else {
        return false;
    };
    let foreground = crate::process::console_tty_owner();
    let proc = proc_arc.lock();
    let is_ctty = proc.thread_group.ctty_raw() == crate::process::ThreadGroup::CTTY_CONSOLE;
    let job = proc.thread_group.job();
    if !is_ctty || !foreground.same_session(job) || job == foreground {
        return false;
    }
    let sig = Signal::SIGTTOU;
    let action = proc.sigactions.get((sig.as_u8() - 1) as usize);
    let ignored = action.handler == crate::signal::SIG_IGN;
    let blocked = (proc.blocked & sig.bit()) != 0;
    !(ignored || blocked)
}

type PtyPeerOpenCallback = fn(u64, u32, u64, u32) -> Result<crate::FileDescriptor, SyscallError>;
static PTY_PEER_OPEN_CB: spin::Once<PtyPeerOpenCallback> = spin::Once::new();

/// Register the VFS `devpts` callback used by `ioctl(master_fd, TIOCGPTPEER, flags)`.
pub fn register_pty_peer_open_callback(cb: PtyPeerOpenCallback) {
    PTY_PEER_OPEN_CB.call_once(|| cb);
}

/// Open a new PTY slave `FileDescriptor` for `(devpts_instance, index, generation, open_flags)` via `devpts`.
pub(crate) fn open_slave_peer_descriptor(
    devpts_instance: u64,
    index: u32,
    generation: u64,
    open_flags: u32,
) -> Result<crate::FileDescriptor, SyscallError> {
    let cb = PTY_PEER_OPEN_CB
        .get()
        .copied()
        .ok_or(SyscallError::ENOTTY)?;
    cb(devpts_instance, index, generation, open_flags)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
pub(crate) static PTY_TEST_SERIAL: spin::Mutex<()> = spin::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    fn read_to_vec(ep: &PtyEndpoint, cap: usize, nonblock: bool) -> Result<Vec<u8>, SyscallError> {
        let mut buf = alloc::vec![0u8; cap];
        let mut out = Vec::new();
        let n = ep.read_with_commit(&mut buf, nonblock, &mut |bytes| {
            out.extend_from_slice(bytes);
            Ok(())
        })?;
        assert_eq!(out.len(), n);
        Ok(out)
    }

    #[test]
    fn pty_allocate_lock_unlock_and_reuse_generation() {
        let _guard = PTY_TEST_SERIAL.lock();

        let master = allocate_pty(1000, 1000).expect("allocate pty");
        let idx = master.index();
        let gen1 = master.generation();
        assert!(gen1 >= 2);

        let pair = get_pty_by_generation(gen1).expect("lookup live pty");
        assert!(pair.is_locked());

        // Opening locked slave must fail with EIO.
        assert_eq!(open_slave(idx, gen1).err(), Some(SyscallError::EIO));

        // Unlock and open slave.
        pair.set_locked(false);
        let slave = open_slave(idx, gen1).expect("open unlocked slave");
        let info = lookup_active_pty(idx).expect("devpts info");
        assert_eq!(info.uid, 1000);
        assert_eq!(info.gid, 1000);
        assert_eq!(info.generation, gen1);

        // Close both ends -> slot reclaimed and generation never reused.
        drop(slave);
        drop(master);
        drop(pair);
        assert!(get_pty_by_generation(gen1).is_none());

        let master2 = allocate_pty(0, 0).expect("allocate second pty");
        assert_ne!(master2.generation(), gen1);
        drop(master2);
    }

    #[test]
    fn pty_canonical_editing_echo_lines_and_eof() {
        let _guard = PTY_TEST_SERIAL.lock();

        let master = allocate_pty(0, 0).expect("allocate pty");
        let pair = get_pty_by_generation(master.generation()).unwrap();
        pair.set_locked(false);
        let slave = open_slave(master.index(), master.generation()).expect("open slave");

        // Type "ab" + DEL + "c\r" -> ICRNL turns '\r' into '\n', VERASE erases 'b'.
        assert_eq!(master.write(b"ab\x7fc\r", true).unwrap(), 5);

        // Slave receives "ac\n".
        assert_eq!(read_to_vec(&slave, 64, true).unwrap(), b"ac\n");

        // Master receives echo: "ab" + "\x08 \x08" + "c\r\n" (OPOST|ONLCR).
        assert_eq!(read_to_vec(&master, 64, true).unwrap(), b"ab\x08 \x08c\r\n");

        // Two lines committed together must be returned one line per read().
        assert_eq!(master.write(b"one\ntwo\n", true).unwrap(), 8);
        assert_eq!(read_to_vec(&slave, 64, true).unwrap(), b"one\n");
        assert_eq!(read_to_vec(&slave, 64, true).unwrap(), b"two\n");
        assert_eq!(
            read_to_vec(&slave, 64, true).err(),
            Some(SyscallError::EAGAIN)
        );

        // VKILL (^U) clears edit buffer before newline.
        assert_eq!(master.write(b"junk\x15ok\n", true).unwrap(), 8);
        assert_eq!(read_to_vec(&slave, 64, true).unwrap(), b"ok\n");

        // VEOF (^D) on non-empty edit flushes without newline; second ^D delivers 0-byte EOF.
        assert_eq!(master.write(b"abc\x04\x04", true).unwrap(), 5);
        assert_eq!(read_to_vec(&slave, 64, true).unwrap(), b"abc");
        assert_eq!(read_to_vec(&slave, 64, true).unwrap(), b"");
        assert_eq!(
            read_to_vec(&slave, 64, true).err(),
            Some(SyscallError::EAGAIN)
        );

        drop(slave);
        drop(master);
    }

    #[test]
    fn pty_raw_mode_and_efault_rollback() {
        let _guard = PTY_TEST_SERIAL.lock();

        let master = allocate_pty(0, 0).expect("allocate pty");
        let pair = get_pty_by_generation(master.generation()).unwrap();
        pair.set_locked(false);
        let slave = open_slave(master.index(), master.generation()).expect("open slave");

        // Switch to raw mode (!ICANON, !ECHO, !OPOST, VMIN=1, VTIME=0).
        let mut raw_t = ConsoleTermios::from_bytes(&pair.get_termios_bytes());
        raw_t.c_lflag &= !(ICANON | ECHO | ISIG);
        raw_t.c_oflag &= !OPOST;
        raw_t.c_iflag &= !ICRNL;
        raw_t.c_cc[VMIN] = 1;
        raw_t.c_cc[VTIME] = 0;
        pair.set_termios_bytes(slave.endpoint_ref(), &raw_t.to_bytes(), false)
            .unwrap();

        // Master writes bytes without newline -> immediately readable by slave, zero echo.
        assert_eq!(master.write(b"xyz", true).unwrap(), 3);
        assert_eq!(
            read_to_vec(&master, 16, true).err(),
            Some(SyscallError::EAGAIN)
        );

        // Simulate EFAULT during copyout -> bytes must remain intact for next read.
        let mut scratch = [0u8; 8];
        let fault = slave.read_with_commit(&mut scratch, true, &mut |_| Err(SyscallError::EFAULT));
        assert_eq!(fault, Err(SyscallError::EFAULT));
        assert_eq!(read_to_vec(&slave, 8, true).unwrap(), b"xyz");

        // Slave writes raw '\n' -> master receives '\n' (no '\r\n' since !OPOST).
        assert_eq!(slave.write(b"hi\n", true).unwrap(), 3);
        assert_eq!(read_to_vec(&master, 8, true).unwrap(), b"hi\n");

        drop(slave);
        drop(master);
    }

    #[test]
    fn pty_hup_and_peer_close_semantics() {
        let _guard = PTY_TEST_SERIAL.lock();

        // Case 1: Master before slave ever opened has no HUP.
        let master = allocate_pty(0, 0).expect("allocate pty");
        let pair = get_pty_by_generation(master.generation()).unwrap();
        let st_initial = master.endpoint_ref().poll_status();
        assert!(!st_initial.hup);
        assert_eq!(
            read_to_vec(&master, 16, true).err(),
            Some(SyscallError::EAGAIN)
        );

        // Open slave, write buffered data, then close slave -> master drains then gets EIO + HUP.
        pair.set_locked(false);
        let slave = open_slave(master.index(), master.generation()).expect("open slave");
        assert_eq!(slave.write(b"bye", true).unwrap(), 3);
        drop(slave);

        let st_after_slave_close = master.endpoint_ref().poll_status();
        assert!(st_after_slave_close.hup);
        assert!(st_after_slave_close.readable);
        assert_eq!(read_to_vec(&master, 16, true).unwrap(), b"bye");
        assert_eq!(
            read_to_vec(&master, 16, true).err(),
            Some(SyscallError::EIO)
        );
        drop(master);
        drop(pair);

        // Case 2: Master closes while slave open -> slave drains then gets EOF (0) + HUP, write -> EIO.
        let master2 = allocate_pty(0, 0).expect("allocate pty 2");
        let pair2 = get_pty_by_generation(master2.generation()).unwrap();
        pair2.set_locked(false);
        let slave2 = open_slave(master2.index(), master2.generation()).expect("open slave 2");
        assert_eq!(master2.write(b"last\n", true).unwrap(), 5);
        drop(master2);

        let st_slave = slave2.endpoint_ref().poll_status();
        assert!(st_slave.hup);
        assert!(st_slave.readable);
        assert_eq!(read_to_vec(&slave2, 16, true).unwrap(), b"last\n");
        assert_eq!(read_to_vec(&slave2, 16, true).unwrap(), b"");
        assert_eq!(slave2.write(b"x", true).err(), Some(SyscallError::EIO));

        drop(slave2);
        drop(pair2);
    }

    #[test]
    fn pty_isig_flushes_input_and_echoes_caret() {
        let _guard = PTY_TEST_SERIAL.lock();

        let mut disc = NttyDiscipline::try_new().expect("discipline");
        let (n1, sigs1, _, _, _) = disc.process_master_input(b"hello");
        assert_eq!(n1, 5);
        assert_eq!(sigs1.count, 0);
        assert_eq!(disc.canon_edit_len, 5);

        let (n2, sigs2, echoed, _, flushed) = disc.process_master_input(b"\x03");
        assert_eq!(n2, 1);
        assert_eq!(sigs2.count, 1);
        assert_eq!(sigs2.signals[0], Some(Signal::SIGINT));
        assert!(echoed);
        assert!(flushed);
        // Default !NOFLSH clears both pending input edit buffer and pending output on ISIG, then echoes ^C.
        assert_eq!(disc.canon_edit_len, 0);

        let mut out = [0u8; 16];
        let cap = out.len();
        let m = disc.master_rx.pop_into(&mut out, cap);
        assert_eq!(&out[..m], b"^C");
    }

    #[test]
    fn pty_canon_max_line_onlcr_pollout_and_session_guards() {
        let _guard = PTY_TEST_SERIAL.lock();

        // 1. 4095 regular bytes + '\n' must commit cleanly and keep master_can_write() true.
        let mut disc = NttyDiscipline::try_new().expect("discipline");
        let line = alloc::vec![b'a'; PTY_QUEUE_CAP - 1];
        let (n1, _, _, _, _) = disc.process_master_input(&line);
        assert_eq!(n1, PTY_QUEUE_CAP - 1);
        assert!(
            disc.master_can_write(),
            "poll(POLLOUT) must remain writable at 4095 uncommitted bytes when slave_rx is empty"
        );
        let (n2, _, _, committed, _) = disc.process_master_input(b"\n");
        assert_eq!(n2, 1);
        assert!(committed);
        assert_eq!(disc.slave_readable_bytes(), PTY_QUEUE_CAP);

        // 2. Under OPOST|ONLCR, slave_can_write requires >= 2 bytes free so poll(POLLOUT) won't livelock.
        disc.flush_output();
        for _ in 0..(PTY_QUEUE_CAP - 1) {
            assert!(disc.master_rx.push(b'x'));
        }
        assert_eq!(disc.master_rx.available(), 1);
        assert!(!disc.slave_can_write());
        assert_eq!(disc.process_slave_output(b"\n"), 0);

        // 3. Cross-session /dev/tty open is rejected with ENXIO; attach after master close fails EIO.
        let master = allocate_pty(1000, 1000).expect("allocate pty");
        let gen = master.generation();
        let pair = get_pty_by_generation(gen).expect("pair");
        pair.set_locked(false);
        let slave = open_slave(master.index(), gen).expect("open slave");

        assert_eq!(
            pair.attach_session(
                slave.endpoint_ref(),
                JobGroup::new_session(100),
                false,
                false
            ),
            Ok(None)
        );
        assert_eq!(
            open_slave_by_generation(gen, 200).err(),
            Some(SyscallError::ENXIO)
        );
        let tty_ok = open_slave_by_generation(gen, 100).expect("owner session /dev/tty");
        drop(tty_ok);

        // Steal from session 100 to session 200 -> session 100 immediately denied.
        assert_eq!(
            pair.attach_session(slave.endpoint_ref(), JobGroup::new_session(200), true, true),
            Ok(Some(100))
        );
        assert_eq!(
            open_slave_by_generation(gen, 100).err(),
            Some(SyscallError::ENXIO)
        );

        // Close master -> attach_session must reject with EIO and ACTIVE_PTY_SESSIONS must return to 0.
        let before_drop = ACTIVE_PTY_SESSIONS.load(Ordering::Acquire);
        assert!(before_drop >= 1);
        drop(master);
        assert_eq!(
            pair.attach_session(
                slave.endpoint_ref(),
                JobGroup::new_session(300),
                false,
                false
            ),
            Err(SyscallError::EIO)
        );
        drop(slave);
        drop(pair);
    }

    #[test]
    fn pty_winsize_wire_roundtrip() {
        let ws = WinSize {
            ws_row: 40,
            ws_col: 120,
            ws_xpixel: 960,
            ws_ypixel: 640,
        };
        assert_eq!(WinSize::from_bytes(&ws.to_bytes()), ws);
    }

    #[test]
    fn pty_vhangup_revokes_slave_io_and_detaches_session() {
        let master = allocate_pty(0, 0).expect("allocate pty");
        let gen = master.generation();
        let pair = get_pty_by_generation(gen).expect("pair");
        pair.set_locked(false);
        let slave = open_slave(master.index(), gen).expect("open slave");
        let owner = JobGroup::new_session(4242);
        assert_eq!(
            pair.attach_session(slave.endpoint_ref(), owner, false, false),
            Ok(None)
        );

        // Before vhangup, slave is writable and not hungup.
        let st_before = slave.endpoint_ref().poll_status();
        assert!(st_before.writable);
        assert!(!st_before.hup);

        // vhangup revokes the controlling PTY for session 4242.
        assert!(vhangup_session_ctty(owner));
        assert_eq!(pair.session_sid(), None);

        // Only this open is revoked. Its read returns EOF and write returns EIO.
        let st_after = slave.endpoint_ref().poll_status();
        assert!(st_after.hup);
        assert!(!st_after.writable);

        let mut buf = [0u8; 16];
        let mut committed = false;
        assert_eq!(
            slave.read_with_commit(&mut buf, true, &mut |_| {
                committed = true;
                Ok(())
            }),
            Ok(0)
        );
        assert!(!committed);
        assert_eq!(slave.write(b"hi", true), Err(SyscallError::EIO));
        let fresh = open_slave(master.index(), gen).expect("reopen after vhangup");
        assert!(fresh.endpoint_ref().poll_status().writable);
        assert_eq!(fresh.write(b"hi", true), Ok(2));
        drop(fresh);
        drop(slave);
        drop(master);
        drop(pair);
    }

    #[test]
    fn issue_908_vhangup_isolates_reopens_ioctls_and_epoll() {
        use crate::epoll::{self, EpollTarget, ReadyEpollEvent, EPOLLHUP, EPOLLIN};
        let _serial = crate::HOSTED_WAIT_KEY_EPOLL_TEST_LOCK.lock();
        let _cpu = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let master = allocate_pty(0, 0).unwrap();
        let pair = &master.pair;
        pair.set_locked(false);
        let gen = master.generation();
        let old = open_slave(master.index(), gen).unwrap();
        let stale = old.endpoint_ref();
        let owner = JobGroup::new_session(90_801);
        pair.attach_session(stale, owner, false, false).unwrap();
        let ep = epoll::create_epoll_instance().unwrap();
        let add = |endpoint: PtyEndpointRef, data| {
            epoll::epoll_ctl_add(
                &ep,
                4,
                endpoint.wait_key(),
                908,
                EpollTarget::Pty(endpoint),
                EPOLLIN,
                data,
            )
            .unwrap();
        };
        add(stale, 1);

        // vhangup during a failed usercopy must suppress the old rollback.
        master.write(b"old\n", true).unwrap();
        assert_eq!(
            old.read_with_commit(&mut [0; 16], true, &mut |_| {
                assert!(vhangup_session_ctty(owner));
                Err(SyscallError::EFAULT)
            }),
            Err(SyscallError::EFAULT)
        );
        let fresh = open_slave(master.index(), gen).unwrap();
        let live = fresh.endpoint_ref();
        let new_owner = JobGroup::new_session(90_802);
        assert_eq!(
            pair.attach_session(stale, new_owner, false, false),
            Err(SyscallError::EIO)
        );
        pair.attach_session(live, new_owner, false, false).unwrap();
        let tty = open_slave_by_generation(gen, new_owner.sid).unwrap();
        assert_eq!(read_to_vec(&tty, 16, true), Err(SyscallError::EAGAIN));
        // Same numeric fd and same wait key, different open description.
        add(live, 2);
        let mut out = [ReadyEpollEvent::default(); 2];
        assert_eq!(ep.collect_ready_events(2, &mut out), Ok(1));
        assert_eq!((out[0].data, out[0].events), (1, EPOLLHUP));

        master.write(b"new\n", true).unwrap();
        assert_eq!(read_to_vec(&old, 16, true).unwrap(), b"");
        assert_eq!(old.write(b"x", true), Err(SyscallError::EIO));
        assert_eq!(
            pair.set_termios_bytes(stale, &[0; TERMIOS_SIZE], true),
            Err(SyscallError::EIO)
        );
        assert_eq!(
            pair.set_termios2_bytes(stale, &[0; TERMIOS2_SIZE], true),
            Err(SyscallError::EIO)
        );
        assert_eq!(pair.flush_queues(stale, TCIOFLUSH), Err(SyscallError::EIO));
        assert_eq!(
            pair.set_winsize(stale, WinSize::DEFAULT),
            Err(SyscallError::EIO)
        );
        assert_eq!(pair.flow_control(stale, TCOOFF), Err(SyscallError::EIO));
        assert_eq!(pair.drain_output(stale), Err(SyscallError::EIO));
        assert!(!stale.poll_status().readable);
        assert!(live.poll_status().readable);
        drop(old);
        assert_eq!(ep.collect_ready_events(2, &mut out), Ok(1));
        assert_eq!((out[0].data, out[0].events), (2, EPOLLIN));
        assert_eq!(read_to_vec(&fresh, 16, true).unwrap(), b"new\n");
        // Failed master copyout must not restore the old session's echo.
        fresh.write(b"reply", true).unwrap();
        assert_eq!(
            master.read_with_commit(&mut [0; 16], true, &mut |_| {
                assert!(vhangup_session_ctty(new_owner));
                Err(SyscallError::EFAULT)
            }),
            Err(SyscallError::EFAULT)
        );
        assert_eq!(read_to_vec(&master, 16, true), Err(SyscallError::EAGAIN));
        assert!(live.poll_status().hup);
        assert!(tty.endpoint_ref().poll_status().hup);

        // `TCOOFF` / `TCIOFF` from a revoked slave must NOT block a reopened
        // slave's output to master after `vhangup`, while master's own
        // `master_output_stopped` stays intact across slave vhangup.
        let flow_slave = open_slave(master.index(), gen).unwrap();
        let flow_owner = JobGroup::new_session(90_803);
        pair.attach_session(flow_slave.endpoint_ref(), flow_owner, false, false)
            .unwrap();
        pair.flow_control(flow_slave.endpoint_ref(), TCOOFF)
            .unwrap();
        pair.flow_control(flow_slave.endpoint_ref(), TCIOFF)
            .unwrap();
        pair.flow_control(master.endpoint_ref(), TCOOFF).unwrap();
        assert_eq!(pair.flow_state(), (true, true));
        assert!(vhangup_session_ctty(flow_owner));
        assert_eq!(
            pair.flow_state(),
            (false, false),
            "vhangup must clear revoked slave output_stopped and input_stopped"
        );
        let reopened = open_slave(master.index(), gen).unwrap();
        reopened.write(b"resumed", true).unwrap();
        assert!(
            master.endpoint_ref().poll_status().readable,
            "master must see reopened slave output without stale TCOOFF"
        );
        assert_eq!(read_to_vec(&master, 16, true).unwrap(), b"resumed");
        // Master's own TCOOFF still gates slave reads until master sends TCOON.
        master.write(b"held\n", true).unwrap();
        assert!(!reopened.endpoint_ref().poll_status().readable);
        pair.flow_control(master.endpoint_ref(), TCOON).unwrap();
        assert!(reopened.endpoint_ref().poll_status().readable);
        assert_eq!(read_to_vec(&reopened, 16, true).unwrap(), b"held\n");
        epoll::close_epoll_instance(ep.id);
    }

    #[test]
    fn pty_tiocoutq_tcxonc_and_tcsbrk_flow_control() {
        let master = allocate_pty(0, 0).expect("allocate pty");
        let gen = master.generation();
        let pair = get_pty_by_generation(gen).expect("pair");
        pair.set_locked(false);
        let slave = open_slave(master.index(), gen).expect("open slave");

        // Initially output queue is empty and TCSBRK drains immediately.
        assert_eq!(pair.output_queue_bytes(slave.endpoint_ref()), 0);
        assert_eq!(pair.drain_output(slave.endpoint_ref()), Ok(()));

        // Slave write delivers directly to the master receive queue when flow
        // is enabled, so TIOCOUTQ is 0 and tcdrain() completes immediately.
        assert_eq!(slave.write(b"abc", true), Ok(3));
        assert_eq!(pair.output_queue_bytes(slave.endpoint_ref()), 0);
        assert_eq!(pair.drain_output(slave.endpoint_ref()), Ok(()));
        assert_eq!(pair.readable_bytes(master.endpoint_ref()), 3);

        // TCXONC(TCOOFF) pauses master reads & POLLIN; held bytes appear in TIOCOUTQ.
        assert_eq!(pair.flow_control(slave.endpoint_ref(), TCOOFF), Ok(()));
        assert_eq!(pair.flow_state(), (true, false));
        assert_eq!(pair.output_queue_bytes(slave.endpoint_ref()), 3);
        assert_eq!(pair.readable_bytes(master.endpoint_ref()), 0);
        assert!(!master.endpoint_ref().poll_status().readable);
        let mut buf = [0u8; 8];
        assert_eq!(
            master.read_with_commit(&mut buf, true, &mut |_| Ok(())),
            Err(SyscallError::EAGAIN)
        );

        // TCXONC(TCOON) resumes output: TIOCOUTQ drops back to 0 and master reads cleanly.
        assert_eq!(pair.flow_control(slave.endpoint_ref(), TCOON), Ok(()));
        assert_eq!(pair.flow_state(), (false, false));
        assert_eq!(pair.output_queue_bytes(slave.endpoint_ref()), 0);
        assert_eq!(pair.readable_bytes(master.endpoint_ref()), 3);
        assert!(master.endpoint_ref().poll_status().readable);
        let mut out = [0u8; 8];
        let n = master
            .read_with_commit(&mut buf, true, &mut |slice| {
                out[..slice.len()].copy_from_slice(slice);
                Ok(())
            })
            .expect("master read");
        assert_eq!(&out[..n], b"abc");
        assert_eq!(pair.output_queue_bytes(slave.endpoint_ref()), 0);
        assert_eq!(pair.drain_output(slave.endpoint_ref()), Ok(()));

        // TCIOFF/TCION toggle input_stopped AND transmit VSTOP/VSTART to the peer.
        assert_eq!(pair.flow_control(slave.endpoint_ref(), TCIOFF), Ok(()));
        assert_eq!(pair.flow_state(), (false, true));
        assert!(master.endpoint_ref().poll_status().readable);
        let mut xbuf = [0u8; 4];
        let mut xout = [0u8; 4];
        let xn = master
            .read_with_commit(&mut xbuf, true, &mut |slice| {
                xout[..slice.len()].copy_from_slice(slice);
                Ok(())
            })
            .expect("master reads VSTOP");
        assert_eq!(&xout[..xn], &[0x13]);

        assert_eq!(pair.flow_control(slave.endpoint_ref(), TCION), Ok(()));
        assert_eq!(pair.flow_state(), (false, false));
        let xn = master
            .read_with_commit(&mut xbuf, true, &mut |slice| {
                xout[..slice.len()].copy_from_slice(slice);
                Ok(())
            })
            .expect("master reads VSTART");
        assert_eq!(&xout[..xn], &[0x11]);

        assert_eq!(
            pair.flow_control(slave.endpoint_ref(), 99),
            Err(SyscallError::EINVAL)
        );

        drop(slave);
        drop(master);
        drop(pair);
    }

    #[test]
    fn pty_job_control_sigttin_sigttou_and_orphaned_pgrp() {
        // The OOM test must not see the dying process of this test.
        let _serial = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let master = allocate_pty(0, 0).expect("allocate pty");
        let gen = master.generation();
        let pair = get_pty_by_generation(gen).expect("pair");
        pair.set_locked(false);
        let slave = open_slave(master.index(), gen).expect("open slave");

        let sid = 920usize;
        let bg_pid = 921usize;
        let fg_proc = crate::process::Process::try_new_pcb(
            sid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("jc-fg", ""),
            120,
        )
        .expect("fg pcb");
        let bg_proc = crate::process::Process::try_new_pcb(
            bg_pid,
            sid,
            crate::process::ProcessNameSnapshot::from_parts("jc-bg", ""),
            120,
        )
        .expect("bg pcb");
        let foreground = fg_proc.lock().thread_group.job();
        let background = foreground.new_group(bg_pid);
        bg_proc.lock().thread_group.set_job(background);
        assert_eq!(
            pair.attach_session(slave.endpoint_ref(), foreground, false, false),
            Ok(None)
        );
        assert!(fg_proc.lock().thread_group.try_claim_ctty_pty(gen).is_ok());
        assert!(bg_proc.lock().thread_group.try_claim_ctty_pty(gen).is_ok());

        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            while table.len() <= bg_pid {
                table.try_push(None).expect("table grow");
            }
            *table.get_mut(sid).unwrap() = Some(fg_proc.clone());
            *table.get_mut(bg_pid).unwrap() = Some(bg_proc.clone());
        }
        let prev_cur = crate::process::current_pid();
        crate::process::set_current_pid(Some(bg_pid));

        // Non-orphaned background pgrp with SIGTTIN ignored -> EIO; SIGTTOU ignored -> allowed.
        {
            let bg = bg_proc.lock();
            let mut actions = bg.sigactions.lock();
            let ign = crate::signal::SigAction {
                handler: crate::signal::SIG_IGN,
                ..crate::signal::SigAction::default_action()
            };
            actions[(Signal::SIGTTIN.as_u8() - 1) as usize] = ign;
            actions[(Signal::SIGTTOU.as_u8() - 1) as usize] = ign;
        }
        assert_eq!(pair.check_slave_job_control(true), Err(SyscallError::EIO));
        assert_eq!(pair.check_slave_job_control(false), Ok(()));

        // Reset to SIG_DFL and orphan the pgrp (parent dies): BOTH read and write fail EIO.
        {
            let bg = bg_proc.lock();
            let mut actions = bg.sigactions.lock();
            actions[(Signal::SIGTTIN.as_u8() - 1) as usize] =
                crate::signal::SigAction::default_action();
            actions[(Signal::SIGTTOU.as_u8() - 1) as usize] =
                crate::signal::SigAction::default_action();
        }
        fg_proc.lock().state = crate::process::ProcessState::Zombie;
        assert_eq!(pair.check_slave_job_control(true), Err(SyscallError::EIO));
        assert_eq!(pair.check_slave_job_control(false), Err(SyscallError::EIO));

        // Moving bg_pid into foreground allows both read and write immediately.
        assert_eq!(
            pair.set_fg_pgid(slave.endpoint_ref(), foreground, background),
            Ok(())
        );
        assert_eq!(pair.check_slave_job_control(true), Ok(()));
        assert_eq!(pair.check_slave_job_control(false), Ok(()));

        // Hold all signals pending so even the positive control never
        // executes a default action or needs a live scheduler.
        let watched = Signal::SIGINT.bit() | Signal::SIGWINCH.bit() | Signal::SIGHUP.bit();
        let old_id = {
            let mut p = bg_proc.lock();
            p.blocked |= watched;
            p.thread_group.id()
        };
        assert_eq!(pair.write_master(&[3], true), Ok(1));
        assert_ne!(bg_proc.lock().pending_bits() & Signal::SIGINT.bit(), 0);

        // Recreating the same numbered group in the same session must
        // not inherit the old terminal binding, even for the same task.
        let next = foreground.new_group(bg_pid);
        bg_proc.lock().thread_group.set_job(next);
        assert!(matches!(
            crate::signal::send_tty_signal_deferred(bg_pid, Signal::SIGWINCH, old_id, background),
            Err(crate::signal::SignalError::NoSuchProcess)
        ));
        pair.set_winsize(
            slave.endpoint_ref(),
            WinSize {
                ws_row: 25,
                ..WinSize::DEFAULT
            },
        )
        .unwrap();
        assert_eq!(bg_proc.lock().pending_bits() & Signal::SIGWINCH.bit(), 0);

        // Replace the PCB at the very same numeric slot. A process pin
        // remains necessary even for a new member of the original job.
        let replacement = crate::process::Process::try_new_pcb(
            bg_pid,
            sid,
            crate::process::ProcessNameSnapshot::from_parts("jc-reused", ""),
            120,
        )
        .unwrap();
        {
            let mut p = replacement.lock();
            p.blocked |= watched;
            p.thread_group.set_job(background);
        }
        *crate::process::PROCESS_TABLE
            .lock()
            .get_mut(bg_pid)
            .unwrap() = Some(replacement.clone());
        assert!(matches!(
            crate::signal::send_tty_signal_deferred(bg_pid, Signal::SIGWINCH, old_id, background),
            Err(crate::signal::SignalError::NoSuchProcess)
        ));
        let foreign = JobGroup::new_session(sid).new_group(bg_pid);
        replacement.lock().thread_group.set_job(foreign);
        assert_eq!(
            pair.set_fg_pgid(slave.endpoint_ref(), foreground, foreign),
            Err(SyscallError::EPERM)
        );
        assert_eq!(crate::process::job_in_session(bg_pid, foreground), None);
        assert_eq!(pair.write_master(&[3], true), Ok(1));
        pair.set_winsize(
            slave.endpoint_ref(),
            WinSize {
                ws_row: 26,
                ..WinSize::DEFAULT
            },
        )
        .unwrap();
        let former = pair
            .detach_session(slave.endpoint_ref(), foreground)
            .unwrap();
        crate::tty::deliver_signal_to_job(former, Signal::SIGHUP);
        assert_eq!(replacement.lock().pending_bits() & watched, 0);

        crate::process::set_current_pid(prev_cur);
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            *table.get_mut(sid).unwrap() = None;
            *table.get_mut(bg_pid).unwrap() = None;
        }
        drop(slave);
        drop(master);
        drop(pair);
    }

    #[test]
    fn pty_instances_have_isolated_indices_and_max_cap() {
        let inst_a = 0xAA01_0001;
        let inst_b = 0xBB02_0002;
        let m_a0 = allocate_pty_with_options(PtyAllocOptions {
            devpts_instance: inst_a,
            owner_uid: 100,
            owner_gid: 200,
            mode: 0o620,
            max_ptys: 2,
            owner: None,
        })
        .expect("a0");
        assert_eq!(m_a0.index(), 0);
        assert_eq!(m_a0.devpts_instance(), inst_a);

        // Instance B starts at index 0 independently and cannot see A's PTY.
        assert_eq!(lookup_active_pty_in_instance(inst_b, 0), None);
        assert_eq!(nth_active_pty_in_instance(inst_b, 0), None);

        let m_b0 = allocate_pty_with_options(PtyAllocOptions {
            devpts_instance: inst_b,
            owner_uid: 300,
            owner_gid: 400,
            mode: 0o600,
            max_ptys: 1,
            owner: None,
        })
        .expect("b0");
        assert_eq!(m_b0.index(), 0);
        assert_eq!(m_b0.devpts_instance(), inst_b);
        assert_ne!(m_a0.generation(), m_b0.generation());

        // Instance B max_ptys=1 rejects a second PTY.
        assert_eq!(
            allocate_pty_with_options(PtyAllocOptions {
                devpts_instance: inst_b,
                owner_uid: 300,
                owner_gid: 400,
                mode: 0o600,
                max_ptys: 1,
                owner: None,
            })
            .err(),
            Some(SyscallError::ENOSPC)
        );

        // Cross-instance slave open and setattr fail even with valid generation.
        let pair_a0 = get_pty_by_generation(m_a0.generation()).expect("pair a0");
        pair_a0.set_locked(false);
        assert_eq!(
            open_slave_in_instance(inst_b, 0, m_a0.generation()).err(),
            Some(SyscallError::EIO)
        );
        assert_eq!(
            set_slave_attrs_in_instance(
                inst_b,
                0,
                m_a0.generation(),
                Some(0o666),
                None,
                None,
                false
            )
            .err(),
            Some(SyscallError::ENXIO)
        );

        // Same-instance slave open succeeds.
        let slave_a0 =
            open_slave_in_instance(inst_a, 0, m_a0.generation()).expect("open a0 in inst_a");
        assert_eq!(slave_a0.devpts_instance(), inst_a);
        assert_eq!(nth_active_pty_in_instance(inst_a, 0), Some(0));
        assert_eq!(nth_active_pty_in_instance(inst_a, 1), None);

        drop(slave_a0);
        drop(pair_a0);
        drop(m_b0);
        drop(m_a0);
    }

    #[test]
    fn pty_per_uid_quota_and_root_reserve_prevent_cross_user_starvation() {
        mm::publish_heap_budgets();

        // Policy-level verification of per-UID share and root reserve.
        let uid_a = ResourcePrincipal::effective_host_uid(21_001, true);
        let uid_b = ResourcePrincipal::effective_host_uid(21_002, true);
        let init_root = ResourcePrincipal::effective_host_uid(0, true);
        let unpriv_ceiling = (MAX_PTYS - PTY_ROOT_RESERVE) as u64;

        assert_eq!(
            ResourceLedger::check_policy_only(
                0,
                PTY_MAX_PER_UID as u64,
                uid_a,
                1,
                PTY_QUOTA_POLICY,
            )
            .map_err(map_pty_ledger_err),
            Err(SyscallError::ENOSPC)
        );
        assert_eq!(
            ResourceLedger::check_policy_only(unpriv_ceiling, 0, uid_b, 1, PTY_QUOTA_POLICY,)
                .map_err(map_pty_ledger_err),
            Err(SyscallError::ENOSPC)
        );
        assert_eq!(
            ResourceLedger::check_policy_only(unpriv_ceiling, 0, init_root, 1, PTY_QUOTA_POLICY,)
                .map_err(map_pty_ledger_err),
            Ok(())
        );

        // Live end-to-end test using a compact per-UID cap (per_uid=4) on the
        // production `PTY_LEDGER` (with global=64 so concurrent PTY unit tests
        // never interfere with global count) to verify real `PTY_LEDGER`
        // reservations, per-UID isolation, and release-on-drop.
        let test_policy = QuotaPolicy::global_with_root_reserve(64, 4, 4);
        let make_opts = |uid: u32| PtyAllocOptions {
            devpts_instance: DEFAULT_DEVPTS_INSTANCE,
            owner_uid: uid,
            owner_gid: uid,
            mode: 0o600,
            max_ptys: MAX_PTYS,
            owner: None,
        };

        let mut uid_a_ptys = Vec::new();
        for _ in 0..4 {
            uid_a_ptys.push(
                allocate_pty_with_options_and_policy(make_opts(21_001), uid_a, test_policy)
                    .expect("uid_a within per-UID quota"),
            );
        }
        assert_eq!(
            allocate_pty_with_options_and_policy(make_opts(21_001), uid_a, test_policy).err(),
            Some(SyscallError::ENOSPC)
        );

        // UID B and initial-user_ns root are unaffected by UID A hitting its cap.
        let ep_b = allocate_pty_with_options_and_policy(make_opts(21_002), uid_b, test_policy)
            .expect("uid_b unaffected by uid_a exhaustion");
        let ep_root = allocate_pty_with_options_and_policy(make_opts(0), init_root, test_policy)
            .expect("root unaffected by uid_a exhaustion");

        drop(ep_root);
        drop(ep_b);
        drop(uid_a_ptys);

        // Dedicated isolated ledger verifies exact root-reserve exhaustion under
        // colluding unprivileged UIDs without interference from parallel tests.
        let isolated = ResourceLedger::new(ResourceClass::PtyPair, HeapClass::Vfs);
        let reserve_policy = QuotaPolicy::global_with_root_reserve(12, 4, 4);
        let uid_c = ResourcePrincipal::effective_host_uid(21_003, true);
        let mut guards = Vec::new();
        for _ in 0..4 {
            guards.push(
                isolated
                    .try_reserve(uid_a, 1, reserve_policy)
                    .expect("uid_a slot"),
            );
            guards.push(
                isolated
                    .try_reserve(uid_b, 1, reserve_policy)
                    .expect("uid_b slot"),
            );
        }
        assert_eq!(
            isolated
                .try_reserve(uid_c, 1, reserve_policy)
                .map_err(map_pty_ledger_err)
                .err(),
            Some(SyscallError::ENOSPC)
        );
        let root_guard = isolated
            .try_reserve(init_root, 1, reserve_policy)
            .expect("root allocates from root reserve");
        drop(root_guard);
        drop(guards);

        // Re-allocation for UID A succeeds up to the exact same `per_uid = 4`
        // test cap after release, and the 5th allocation fails again with ENOSPC.
        let mut uid_a_again = Vec::new();
        for _ in 0..4 {
            uid_a_again.push(
                allocate_pty_with_options_and_policy(make_opts(21_001), uid_a, test_policy)
                    .expect("uid_a quota released on close"),
            );
        }
        assert_eq!(
            allocate_pty_with_options_and_policy(make_opts(21_001), uid_a, test_policy).err(),
            Some(SyscallError::ENOSPC)
        );
        drop(uid_a_again);
    }
}
