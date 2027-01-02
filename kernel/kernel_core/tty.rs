//! Minimal Console TTY Line Discipline & Termios State (N2.5 / BusyBox Gate)
//!
//! Provides POSIX-compatible `struct termios` storage (60-byte x86_64 Linux ABI),
//! lock-free IRQ-safe control-character signal latching (`^C` -> `SIGINT`,
//! `^\` -> `SIGQUIT`, `^Z` -> `SIGTSTP`), `ICRNL` carriage-return translation,
//! and allocation-free canonical line editing (`ICANON`, `VERASE`, `VKILL`,
//! `VEOF`, `ECHO`) over the serial/keyboard console.
//!
//! # Lock & IRQ Safety
//! - `on_rx_byte_irq()` is called directly from `serial_interrupt_handler`
//!   (IRQ context) and touches ONLY lock-free atomics (`RX_CONFIG` and
//!   `PENDING_TTY_SIGNALS`). It never acquires `PROCESS_TABLE`, PCB locks,
//!   or heap allocations.
//! - `drain_pending_tty_signals()` runs in deferred soft-progress context
//!   (and at console read entry), scans `PROCESS_TABLE` into a fixed stack
//!   array (32 process identities, zero heap allocations), and delivers latched
//!   signals to the controlling terminal's foreground process group.

use crate::process::{JobGroup, ProcessState, PROCESS_TABLE};
use crate::signal::Signal;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Mutex;

/// Wait queue for user console writes blocked on `SERIAL_TX_RING` backpressure.
static CONSOLE_TX_WAIT_QUEUE: net::WaitQueue = net::WaitQueue::new_const();
/// Lock-free IRQ4/backstop latch indicating UART TX space became available.
static CONSOLE_TX_WAKE_PENDING: AtomicBool = AtomicBool::new(false);
/// Bounded wait-queue sleep slice (5 ms) as a backstop while UART drains.
const CONSOLE_TX_WAIT_SLICE_NS: u64 = 5_000_000;

/// IRQ-safe callback registered with `drivers::vga_buffer` and invoked after
/// releasing serial locks whenever bytes drain or backpressure completes.
pub fn on_serial_tx_space_irq() {
    CONSOLE_TX_WAKE_PENDING.store(true, Ordering::Release);
    // Must use `request_soft_progress_from_irq()` (sets BOTH
    // `IRQ_SOFT_PROGRESS_PENDING` and `DEFERRED_BIT_SOFT_PROGRESS`) so TX-only
    // IRQs actually dispatch `drain_pending_tty_signals()`.
    crate::scheduler_hook::request_soft_progress_from_irq();
}

/// Process-context blocking wait invoked by `ConsoleWrite` when the user
/// budget of `SERIAL_TX_RING` is full. Sleeps on `CONSOLE_TX_WAIT_QUEUE`
/// (allowing unrelated tasks to run on this CPU) and returns `false` promptly
/// when a fatal or deliverable interrupting signal is pending.
pub fn wait_console_tx_space(observed_drain_seq: u64) -> bool {
    let signal_pending = || {
        crate::process::current_pid().is_some_and(|pid| {
            crate::process::wait_should_abort(pid)
                || crate::signal::has_pending_sigkill(pid)
                || crate::signal::has_deliverable_signal(pid)
        })
    };
    if signal_pending() {
        return false;
    }
    let epoch = CONSOLE_TX_WAIT_QUEUE.wake_epoch();
    if drivers::vga_buffer::serial_tx_drain_seq() != observed_drain_seq
        || drivers::vga_buffer::serial_tx_user_space_available()
    {
        return true;
    }
    if crate::process::current_pid().is_none() {
        crate::scheduler_hook::cond_resched();
        core::hint::spin_loop();
        return true;
    }
    match CONSOLE_TX_WAIT_QUEUE.wait_since(epoch, Some(CONSOLE_TX_WAIT_SLICE_NS)) {
        net::WaitOutcome::Interrupted => false,
        net::WaitOutcome::NoProcess => {
            crate::scheduler_hook::cond_resched();
            core::hint::spin_loop();
            true
        }
        _ => !signal_pending(),
    }
}

/// Wire the IRQ4 space waker and process-context waiter into `drivers::vga_buffer`.
pub fn register_console_tx_hooks() {
    drivers::vga_buffer::register_serial_tx_space_waker(on_serial_tx_space_irq);
    drivers::vga_buffer::register_console_tx_waiter(wait_console_tx_space);
}

/// Linux x86_64 kernel UAPI `struct termios` wire size in bytes (`NCCS = 19`,
/// `include/uapi/asm-generic/termbits.h`: `4*u32 + u8 + [u8; 19] = 36`).
/// Note: glibc's userspace `struct termios` is 60 bytes, but the kernel
/// `TCGETS`/`TCSETS*` syscall ABI is strictly 36 bytes; writing 60 bytes
/// overflows glibc/Go/musl stack buffers by 24 bytes.
pub const TERMIOS_SIZE: usize = 36;
/// Linux x86_64 kernel UAPI `struct termios2` wire size in bytes
/// (`TCGETS2`/`TCSETS2*`: 36-byte `termios` + `c_ispeed: u32` + `c_ospeed: u32` = 44).
pub const TERMIOS2_SIZE: usize = 44;
const NCCS: usize = 19;

// Input flags (`c_iflag`)
pub const ICRNL: u32 = 0x0100;

// Output flags (`c_oflag`)
pub const OPOST: u32 = 0x0001;
pub const ONLCR: u32 = 0x0004;

// Control flags (`c_cflag`)
pub const CS8: u32 = 0x0030;
pub const CREAD: u32 = 0x0080;
pub const HUPCL: u32 = 0x0400;
pub const B38400: u32 = 0x000F;

// Local flags (`c_lflag`)
pub const ISIG: u32 = 0x0001;
pub const ICANON: u32 = 0x0002;
pub const ECHO: u32 = 0x0008;
pub const ECHOE: u32 = 0x0010;
pub const ECHOK: u32 = 0x0020;
pub const IEXTEN: u32 = 0x8000;

// Control character indices (`c_cc`)
pub const VINTR: usize = 0;
pub const VQUIT: usize = 1;
pub const VERASE: usize = 2;
pub const VKILL: usize = 3;
pub const VEOF: usize = 4;
pub const VTIME: usize = 5;
pub const VMIN: usize = 6;
pub const VSTART: usize = 8;
pub const VSTOP: usize = 9;
pub const VSUSP: usize = 10;

// Pending signal latch bits in `PENDING_TTY_SIGNALS`.
const LATCH_SIGINT: u64 = 1 << 0;
const LATCH_SIGQUIT: u64 = 1 << 1;
const LATCH_SIGTSTP: u64 = 1 << 2;

// Bit packing inside `RX_CONFIG`:
//   bits  0..7:  vintr
//   bits  8..15: vquit
//   bits 16..23: vsusp
//   bit  24:     ISIG enabled
//   bit  25:     ICRNL enabled
//   bit  26:     ICANON enabled
const RX_FLAG_ISIG: u64 = 1 << 24;
const RX_FLAG_ICRNL: u64 = 1 << 25;
const RX_FLAG_ICANON: u64 = 1 << 26;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsoleTermios {
    pub c_iflag: u32,
    pub c_oflag: u32,
    pub c_cflag: u32,
    pub c_lflag: u32,
    pub c_line: u8,
    pub c_cc: [u8; NCCS],
    pub c_ispeed: u32,
    pub c_ospeed: u32,
}

impl ConsoleTermios {
    pub const fn posix_default() -> Self {
        let mut cc = [0u8; NCCS];
        cc[VINTR] = 0x03; // ^C
        cc[VQUIT] = 0x1C; // ^\
        cc[VERASE] = 0x7F; // DEL
        cc[VKILL] = 0x15; // ^U
        cc[VEOF] = 0x04; // ^D
        cc[VTIME] = 0;
        cc[VMIN] = 1;
        cc[VSTART] = 0x11; // ^Q
        cc[VSTOP] = 0x13; // ^S
        cc[VSUSP] = 0x1A; // ^Z
        Self {
            c_iflag: ICRNL,
            c_oflag: OPOST | ONLCR,
            c_cflag: B38400 | CS8 | CREAD | HUPCL,
            c_lflag: ISIG | ICANON | ECHO | ECHOE | ECHOK | IEXTEN,
            c_line: 0,
            c_cc: cc,
            c_ispeed: B38400,
            c_ospeed: B38400,
        }
    }

    pub fn to_bytes(&self) -> [u8; TERMIOS_SIZE] {
        let mut out = [0u8; TERMIOS_SIZE];
        out[0..4].copy_from_slice(&self.c_iflag.to_ne_bytes());
        out[4..8].copy_from_slice(&self.c_oflag.to_ne_bytes());
        out[8..12].copy_from_slice(&self.c_cflag.to_ne_bytes());
        out[12..16].copy_from_slice(&self.c_lflag.to_ne_bytes());
        out[16] = self.c_line;
        out[17..36].copy_from_slice(&self.c_cc);
        out
    }

    pub fn from_bytes(raw: &[u8; TERMIOS_SIZE]) -> Self {
        let c_iflag = u32::from_ne_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let c_oflag = u32::from_ne_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let c_cflag = u32::from_ne_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let c_lflag = u32::from_ne_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let c_line = raw[16];
        let mut c_cc = [0u8; NCCS];
        c_cc.copy_from_slice(&raw[17..36]);
        Self {
            c_iflag,
            c_oflag,
            c_cflag,
            c_lflag,
            c_line,
            c_cc,
            c_ispeed: B38400,
            c_ospeed: B38400,
        }
    }

    pub fn to_termios2_bytes(&self) -> [u8; TERMIOS2_SIZE] {
        let mut out = [0u8; TERMIOS2_SIZE];
        out[0..TERMIOS_SIZE].copy_from_slice(&self.to_bytes());
        out[36..40].copy_from_slice(&self.c_ispeed.to_ne_bytes());
        out[40..44].copy_from_slice(&self.c_ospeed.to_ne_bytes());
        out
    }

    pub fn from_termios2_bytes(raw: &[u8; TERMIOS2_SIZE]) -> Self {
        let base: &[u8; TERMIOS_SIZE] = raw[0..TERMIOS_SIZE].try_into().unwrap();
        let mut parsed = Self::from_bytes(base);
        parsed.c_ispeed = u32::from_ne_bytes([raw[36], raw[37], raw[38], raw[39]]);
        parsed.c_ospeed = u32::from_ne_bytes([raw[40], raw[41], raw[42], raw[43]]);
        parsed
    }

    const fn pack_rx_config(&self) -> u64 {
        let mut v = (self.c_cc[VINTR] as u64)
            | ((self.c_cc[VQUIT] as u64) << 8)
            | ((self.c_cc[VSUSP] as u64) << 16);
        if self.c_lflag & ISIG != 0 {
            v |= RX_FLAG_ISIG;
        }
        if self.c_iflag & ICRNL != 0 {
            v |= RX_FLAG_ICRNL;
        }
        if self.c_lflag & ICANON != 0 {
            v |= RX_FLAG_ICANON;
        }
        v
    }
}

const DEFAULT_TERMIOS: ConsoleTermios = ConsoleTermios::posix_default();

static CONSOLE_TERMIOS: Mutex<ConsoleTermios> = Mutex::new(DEFAULT_TERMIOS);
static RX_CONFIG: AtomicU64 = AtomicU64::new(DEFAULT_TERMIOS.pack_rx_config());
static PENDING_TTY_SIGNALS: AtomicU64 = AtomicU64::new(0);

/// Result of classifying one incoming serial/keyboard byte in IRQ context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RxAction {
    /// Deliver this byte to the input buffer (possibly CR->NL translated).
    Data(u8),
    /// Byte matched `VINTR`/`VQUIT`/`VSUSP` under `ISIG` and latched a signal;
    /// caller must schedule soft-progress drain and wake stdin waiters.
    Signal,
}

/// Called under the console ownership lock, including on a handoff.
pub(crate) fn take_latched_signals() -> u64 {
    PENDING_TTY_SIGNALS.swap(0, Ordering::AcqRel)
}

/// Query whether `TOSTOP` is enabled in the console termios `c_lflag`.
#[inline]
pub fn has_tostop() -> bool {
    (CONSOLE_TERMIOS.lock().c_lflag & crate::pty::TOSTOP) != 0
}

/// Flush console input and/or output queues (`TCFLSH`).
pub fn flush_console_queues(selector: u64) -> Result<(), crate::syscall::SyscallError> {
    match selector {
        crate::pty::TCIFLUSH | crate::pty::TCIOFLUSH => {
            flush_console_input();
            Ok(())
        }
        crate::pty::TCOFLUSH => Ok(()),
        _ => Err(crate::syscall::SyscallError::EINVAL),
    }
}

/// Serialize the current console `struct termios` for `TCGETS` (36 bytes).
pub fn get_termios_bytes() -> [u8; TERMIOS_SIZE] {
    CONSOLE_TERMIOS.lock().to_bytes()
}

/// Serialize the current console `struct termios2` for `TCGETS2` (44 bytes).
pub fn get_termios2_bytes() -> [u8; TERMIOS2_SIZE] {
    CONSOLE_TERMIOS.lock().to_termios2_bytes()
}

/// Update the console `struct termios` for `TCSETS`/`TCSETSW`/`TCSETSF` (36 bytes).
pub fn set_termios_bytes(raw: &[u8; TERMIOS_SIZE], flush_input: bool) {
    let parsed = ConsoleTermios::from_bytes(raw);
    let wake_raw = {
        let mut guard = CONSOLE_TERMIOS.lock();
        let was_icanon = (guard.c_lflag & ICANON) != 0;
        let mut updated = parsed;
        updated.c_ispeed = guard.c_ispeed;
        updated.c_ospeed = guard.c_ospeed;
        *guard = updated;
        RX_CONFIG.store(updated.pack_rx_config(), Ordering::Release);
        if !flush_input && was_icanon && (updated.c_lflag & ICANON) == 0 {
            // Promote buffered canonical bytes atomically under `CONSOLE_TERMIOS -> CANON_STATE`
            // so concurrent raw readers cannot consume newer keyboard bytes ahead of
            // already-pumped canonical input.
            let mut canon = CANON_STATE.lock();
            canon.flush_edit_to_ready();
            canon.pending_eof = false;
            canon.ready_len > 0 || drivers::keyboard_available() > 0
        } else {
            false
        }
    };
    if flush_input {
        flush_console_input();
    } else if wake_raw {
        crate::syscall::wake_stdin_waiters();
    }
}

/// Update the console `struct termios2` for `TCSETS2`/`TCSETSW2`/`TCSETSF2` (44 bytes).
pub fn set_termios2_bytes(raw: &[u8; TERMIOS2_SIZE], flush_input: bool) {
    let parsed = ConsoleTermios::from_termios2_bytes(raw);
    let wake_raw = {
        let mut guard = CONSOLE_TERMIOS.lock();
        let was_icanon = (guard.c_lflag & ICANON) != 0;
        *guard = parsed;
        RX_CONFIG.store(parsed.pack_rx_config(), Ordering::Release);
        if !flush_input && was_icanon && (parsed.c_lflag & ICANON) == 0 {
            let mut canon = CANON_STATE.lock();
            canon.flush_edit_to_ready();
            canon.pending_eof = false;
            canon.ready_len > 0 || drivers::keyboard_available() > 0
        } else {
            false
        }
    };
    if flush_input {
        flush_console_input();
    } else if wake_raw {
        crate::syscall::wake_stdin_waiters();
    }
}

/// Lock-free IRQ-safe classifier for incoming serial console bytes.
#[inline]
pub fn on_rx_byte_irq(byte: u8) -> RxAction {
    let cfg = RX_CONFIG.load(Ordering::Acquire);
    if cfg & RX_FLAG_ISIG != 0 && byte != 0 {
        let vintr = (cfg & 0xFF) as u8;
        let vquit = ((cfg >> 8) & 0xFF) as u8;
        let vsusp = ((cfg >> 16) & 0xFF) as u8;
        if byte == vintr {
            PENDING_TTY_SIGNALS.fetch_or(LATCH_SIGINT, Ordering::AcqRel);
            return RxAction::Signal;
        }
        if byte == vquit {
            PENDING_TTY_SIGNALS.fetch_or(LATCH_SIGQUIT, Ordering::AcqRel);
            return RxAction::Signal;
        }
        if byte == vsusp {
            PENDING_TTY_SIGNALS.fetch_or(LATCH_SIGTSTP, Ordering::AcqRel);
            return RxAction::Signal;
        }
    }
    let out = if cfg & RX_FLAG_ICRNL != 0 && byte == b'\r' {
        b'\n'
    } else {
        byte
    };
    RxAction::Data(out)
}

/// Preserve the terminal's snapshot through the table walk. The sender
/// revalidates both process and job lifetimes after selecting a live thread.
pub(crate) fn deliver_signal_to_job(job: JobGroup, signal: Signal) {
    deliver_signal_to_job_with_pin(job, signal, None);
}

/// Deliver a TTY signal to `job`, optionally pinning `SIGTSTP` to an active
/// console or PTY attachment epoch checked atomically under each target's PCB lock.
pub(crate) fn deliver_signal_to_job_with_pin(
    job: JobGroup,
    signal: Signal,
    attach_pin: Option<crate::signal::TtyAttachPin>,
) {
    if job.pgid == 0 || job.generation() == 0 {
        return;
    }
    let cur_pid = crate::process::current_pid();
    let mut own_target = None;
    let mut next_slot = 0usize;
    // Scan PROCESS_TABLE in bounded allocation-free batches and deliver outside
    // the table lock so jobs with >32 processes still signal every peer before
    // stopping the calling thread group last.
    loop {
        // Keep the original 512-byte stack budget.
        let mut targets = [(0usize, 0u64); 32];
        let mut count = 0usize;
        let done;
        {
            let table = PROCESS_TABLE.read();
            let caller_tgid = cur_pid.and_then(|cp| {
                table
                    .get(cp)
                    .and_then(|slot| slot.as_ref())
                    .map(|arc| arc.lock().tgid)
            });
            let table_len = table.len();
            while next_slot < table_len {
                let slot_pid = next_slot;
                next_slot += 1;
                let Some(arc) = &table[slot_pid] else {
                    continue;
                };
                let p = arc.lock();
                // Include surviving thread groups even if the group leader itself
                // called `SYS_exit` and is now a `Zombie` (`thread_group.live() > 0`):
                // process-directed signal delivery selects a live worker thread.
                if p.tgid == slot_pid
                    && p.state != ProcessState::Terminated
                    && p.thread_group.live() > 0
                    && p.thread_group.job() == job
                {
                    if caller_tgid == Some(slot_pid) {
                        own_target = Some((slot_pid, p.thread_group.id()));
                    } else {
                        targets[count] = (slot_pid, p.thread_group.id());
                        count += 1;
                        if count == targets.len() {
                            break;
                        }
                    }
                }
            }
            done = next_slot >= table_len;
        }
        // Deliver to sibling processes in the job BEFORE the calling thread group
        // so a synchronous self-stop (e.g. default SIGTTIN/SIGTTOU) does not leave
        // other pipeline members running until SIGCONT resumes the caller.
        for &(tgid, identity) in &targets[..count] {
            let _ = crate::signal::send_tty_signal_deferred_pinned(
                tgid, signal, identity, job, attach_pin,
            );
        }
        if done {
            break;
        }
    }
    if let Some((tgid, identity)) = own_target {
        let _ =
            crate::signal::send_tty_signal_deferred_pinned(tgid, signal, identity, job, attach_pin);
    }
}

/// Deliver a bitmask of IRQ-latched console TTY signals (`LATCH_SIG*`) to `fg`
/// strictly outside the `CONSOLE_TTY` lock. Console `SIGTSTP` is pinned to the
/// non-reusable `attach_epoch` inside each target's PCB lock so a concurrent
/// hangup (`SIGHUP` + `SIGCONT`), even followed by reattachment of the same
/// session, can never admit a stale `SIGTSTP`.
pub(crate) fn deliver_latched_signals(fg: JobGroup, bits: u64, attach_epoch: u64) {
    if bits == 0 || fg.pgid == 0 || fg.generation() == 0 {
        return;
    }
    if bits & LATCH_SIGINT != 0 {
        deliver_signal_to_job_with_pin(fg, Signal::SIGINT, None);
    }
    if bits & LATCH_SIGQUIT != 0 {
        deliver_signal_to_job_with_pin(fg, Signal::SIGQUIT, None);
    }
    if bits & LATCH_SIGTSTP != 0 && attach_epoch != 0 {
        deliver_signal_to_job_with_pin(
            fg,
            Signal::SIGTSTP,
            Some(crate::signal::TtyAttachPin::Console(attach_epoch)),
        );
    }
}

/// Deliver non-stop latched TTY signals (`SIGINT`/`SIGQUIT`) after a console
/// hangup has already broadcast `SIGHUP` + `SIGCONT` (POSIX `SIGCONT` cancels
/// any pending pre-hangup `SIGTSTP`, and delivering `SIGTSTP` before hangup
/// could synchronously self-stop the session leader before `SIGHUP` runs).
pub(crate) fn deliver_latched_signals_after_hangup(fg: JobGroup, bits: u64) {
    deliver_latched_signals(fg, bits & !LATCH_SIGTSTP, 0);
}

/// Deferred soft-progress drain for TTY signals latched by `on_rx_byte_irq()`.
pub fn drain_pending_tty_signals() {
    if CONSOLE_TX_WAKE_PENDING.swap(false, Ordering::AcqRel) {
        CONSOLE_TX_WAIT_QUEUE.wake_all();
        // Notify only `ConsoleOut` so TX drains never advance `ConsoleStdin`'s
        // epoch (preventing duplicate `EPOLLIN | EPOLLET` events on read-only
        // console watches); `O_RDWR` console epoll watches subscribe to both
        // `ConsoleStdin` and `ConsoleOut` directly.
        crate::wait_key::notify_wait_key(crate::wait_key::WaitKey::ConsoleOut);
    }
    if PENDING_TTY_SIGNALS.load(Ordering::Acquire) == 0 {
        return;
    }
    let (fg, bits, attach_epoch) = crate::process::console_tty_take_signals();
    deliver_latched_signals(fg, bits, attach_epoch);
}

// ============================================================================
// Allocation-Free Canonical Line Discipline Buffer
// ============================================================================

const CANON_BUF_CAP: usize = 512;

struct CanonState {
    /// In-progress editing line (not yet committed by `\n` or `^D`).
    edit: [u8; CANON_BUF_CAP],
    edit_len: usize,
    /// Completed line bytes ready for `read(2)` consumers.
    ready: [u8; CANON_BUF_CAP],
    ready_head: usize,
    ready_len: usize,
    /// Pending zero-byte EOF marker from `VEOF` (`^D`) on an empty line.
    pending_eof: bool,
}

impl CanonState {
    const fn new() -> Self {
        Self {
            edit: [0u8; CANON_BUF_CAP],
            edit_len: 0,
            ready: [0u8; CANON_BUF_CAP],
            ready_head: 0,
            ready_len: 0,
            pending_eof: false,
        }
    }

    fn clear(&mut self) {
        self.edit_len = 0;
        self.ready_head = 0;
        self.ready_len = 0;
        self.pending_eof = false;
    }

    fn push_ready_byte(&mut self, byte: u8) {
        if self.ready_len >= CANON_BUF_CAP {
            return;
        }
        let idx = (self.ready_head + self.ready_len) % CANON_BUF_CAP;
        self.ready[idx] = byte;
        self.ready_len += 1;
    }

    fn flush_edit_to_ready(&mut self) {
        for i in 0..self.edit_len {
            let byte = self.edit[i];
            self.push_ready_byte(byte);
        }
        self.edit_len = 0;
    }

    fn feed_byte(&mut self, byte: u8, verase: u8, vkill: u8, veof: u8) {
        if (verase != 0 && byte == verase) || byte == 0x08 {
            if self.edit_len > 0 {
                self.edit_len -= 1;
            }
            return;
        }
        if vkill != 0 && byte == vkill {
            self.edit_len = 0;
            return;
        }
        if veof != 0 && byte == veof {
            if self.edit_len > 0 {
                self.flush_edit_to_ready();
            } else {
                self.pending_eof = true;
            }
            return;
        }
        if self.edit_len < CANON_BUF_CAP {
            self.edit[self.edit_len] = byte;
            self.edit_len += 1;
        }
        if byte == b'\n' || self.edit_len >= CANON_BUF_CAP {
            self.flush_edit_to_ready();
        }
    }

    fn peek_ready(&self, dst: &mut [u8]) -> usize {
        let n = core::cmp::min(dst.len(), self.ready_len);
        for (i, slot) in dst.iter_mut().take(n).enumerate() {
            *slot = self.ready[(self.ready_head + i) % CANON_BUF_CAP];
        }
        n
    }

    fn consume_ready(&mut self, n: usize) {
        let take = core::cmp::min(n, self.ready_len);
        self.ready_head = (self.ready_head + take) % CANON_BUF_CAP;
        self.ready_len -= take;
        if self.ready_len == 0 {
            self.ready_head = 0;
        }
    }
}

static CANON_STATE: Mutex<CanonState> = Mutex::new(CanonState::new());

/// Serialize the two clears with the canonical drain, never with copyout.
/// The active reader owns input conversion until it returns, so no new line
/// can enter the ready queue between a flush and its consume_ready call.
pub fn flush_console_input() {
    let mut canon = CANON_STATE.lock();
    drivers::keyboard::clear();
    canon.clear();
}

/// Outcome of a non-blocking console read attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleReadOutcome {
    /// Successfully copied `n` bytes (where `n == 0` signals `VEOF` / EOF).
    Ready(usize),
    /// No complete line (or raw byte) is available yet; caller should block.
    WouldBlock,
}

/// Read available console input according to current `ICANON` / `ECHO` flags.
///
/// Copies bytes into user memory via `commit` BEFORE consuming them from the
/// ready queue so an `EFAULT` loses zero input.
pub fn console_read_with_commit<E, F>(
    scratch: &mut [u8],
    commit: F,
) -> Result<ConsoleReadOutcome, E>
where
    F: FnOnce(&[u8]) -> Result<(), E>,
{
    drain_pending_tty_signals();

    let (icanon, echo, verase, vkill, veof) = {
        let t = CONSOLE_TERMIOS.lock();
        (
            t.c_lflag & ICANON != 0,
            t.c_lflag & ECHO != 0,
            t.c_cc[VERASE],
            t.c_cc[VKILL],
            t.c_cc[VEOF],
        )
    };

    // A failed acquisition arms the normal stdin wake path before returning
    // WouldBlock. This also covers the post-enqueue recheck and a preceding
    // reader whose copyout fails without any new keyboard interrupt.
    let Some(mut reader) =
        drivers::keyboard::try_begin_read(Some(crate::syscall::wake_stdin_waiters))
    else {
        return Ok(ConsoleReadOutcome::WouldBlock);
    };
    if !icanon {
        // Drain any bytes previously pumped into `CANON_STATE` before a
        // non-flushing `ICANON -> !ICANON` transition (promoting any residual
        // edit bytes defensively), then fall back to raw keyboard reads.
        let buffered_n = {
            let mut canon = CANON_STATE.lock();
            if canon.edit_len > 0 {
                canon.flush_edit_to_ready();
                canon.pending_eof = false;
            }
            canon.peek_ready(scratch)
        };
        if buffered_n > 0 {
            commit(&scratch[..buffered_n])?;
            CANON_STATE.lock().consume_ready(buffered_n);
            return Ok(ConsoleReadOutcome::Ready(buffered_n));
        }
        // Non-canonical mode: preserve direct raw keyboard reads.
        let n = reader.read_buf_with_commit(scratch, commit)?;
        return if n > 0 {
            Ok(ConsoleReadOutcome::Ready(n))
        } else {
            Ok(ConsoleReadOutcome::WouldBlock)
        };
    }

    // Drain any newly arrived raw bytes into the canonical line buffer only
    // when no complete line or pending EOF is already queued and `ICANON`
    // remains active (re-checked via `RX_CONFIG` under `CANON_STATE` so a
    // concurrent `ICANON -> !ICANON` transition can never strand bytes in `edit`).
    let mut echo_buf = [0u8; 64];
    let mut echo_len = 0usize;
    let (ready_n, is_eof, left_icanon) = {
        let mut canon = CANON_STATE.lock();
        let still_icanon = (RX_CONFIG.load(Ordering::Acquire) & RX_FLAG_ICANON) != 0;
        if !still_icanon {
            if canon.edit_len > 0 {
                canon.flush_edit_to_ready();
            }
            canon.pending_eof = false;
            (canon.peek_ready(scratch), false, true)
        } else {
            while canon.ready_len == 0 && !canon.pending_eof {
                if (RX_CONFIG.load(Ordering::Acquire) & RX_FLAG_ICANON) == 0 {
                    if canon.edit_len > 0 {
                        canon.flush_edit_to_ready();
                    }
                    canon.pending_eof = false;
                    break;
                }
                let Some(ch) = reader.read_char() else {
                    break;
                };
                if echo && echo_len < echo_buf.len() {
                    if ch == b'\n' || (0x20..0x7f).contains(&ch) {
                        echo_buf[echo_len] = ch;
                        echo_len += 1;
                    }
                }
                canon.feed_byte(ch, verase, vkill, veof);
            }
            let still_icanon_after = (RX_CONFIG.load(Ordering::Acquire) & RX_FLAG_ICANON) != 0;
            if !still_icanon_after {
                if canon.edit_len > 0 {
                    canon.flush_edit_to_ready();
                }
                canon.pending_eof = false;
            }
            let n = canon.peek_ready(scratch);
            if n > 0 {
                (n, false, false)
            } else if canon.pending_eof {
                canon.pending_eof = false;
                (0, true, false)
            } else {
                (0, false, !still_icanon_after)
            }
        }
    };

    if echo && echo_len > 0 {
        if let Ok(text) = core::str::from_utf8(&echo_buf[..echo_len]) {
            let mut session = drivers::vga_buffer::ConsoleWrite::begin(
                crate::process::current_pid().unwrap_or(0),
            );
            session.write_str(text);
        }
    }

    if is_eof {
        return Ok(ConsoleReadOutcome::Ready(0));
    }
    if ready_n == 0 {
        if left_icanon {
            let n = reader.read_buf_with_commit(scratch, commit)?;
            return if n > 0 {
                Ok(ConsoleReadOutcome::Ready(n))
            } else {
                Ok(ConsoleReadOutcome::WouldBlock)
            };
        }
        return Ok(ConsoleReadOutcome::WouldBlock);
    }

    commit(&scratch[..ready_n])?;
    CANON_STATE.lock().consume_ready(ready_n);
    Ok(ConsoleReadOutcome::Ready(ready_n))
}

/// Drain newly arrived raw keyboard bytes into `CANON_STATE` when in canonical
/// mode without blocking if another reader currently owns the keyboard lease.
fn pump_canonical_input_if_needed(echo: bool, verase: u8, vkill: u8, veof: u8) {
    {
        let canon = CANON_STATE.lock();
        if canon.ready_len > 0 || canon.pending_eof {
            return;
        }
    }

    let Some(mut reader) =
        drivers::keyboard::try_begin_read(Some(crate::syscall::wake_stdin_waiters))
    else {
        return;
    };

    let mut echo_buf = [0u8; 64];
    let mut echo_len = 0usize;
    {
        let mut canon = CANON_STATE.lock();
        while canon.ready_len == 0 && !canon.pending_eof {
            if (RX_CONFIG.load(Ordering::Acquire) & RX_FLAG_ICANON) == 0 {
                if canon.edit_len > 0 {
                    canon.flush_edit_to_ready();
                }
                canon.pending_eof = false;
                break;
            }
            let Some(ch) = reader.read_char() else {
                break;
            };
            if echo && echo_len < echo_buf.len() {
                if ch == b'\n' || (0x20..0x7f).contains(&ch) {
                    echo_buf[echo_len] = ch;
                    echo_len += 1;
                }
            }
            canon.feed_byte(ch, verase, vkill, veof);
        }
    }
    drop(reader);

    if echo && echo_len > 0 {
        if let Ok(text) = core::str::from_utf8(&echo_buf[..echo_len]) {
            let mut session = drivers::vga_buffer::ConsoleWrite::begin_opt_nonblock(
                crate::process::current_pid().unwrap_or(0),
                true,
            );
            session.write_str(text);
        }
    }
}

/// Snapshot canonical/raw console input availability after pumping newly
/// arrived raw keyboard bytes into `CANON_STATE` when `ICANON` is enabled.
///
/// Returns `(bytes_readable, ready_for_poll)` where `ready_for_poll` is also
/// `true` on a pending zero-byte canonical `VEOF` (`^D`) so `poll`/`epoll`
/// wake readers to observe EOF while `FIONREAD` reports `0` bytes.
fn console_input_status() -> (usize, bool) {
    let (icanon, echo, verase, vkill, veof) = {
        let t = CONSOLE_TERMIOS.lock();
        (
            t.c_lflag & ICANON != 0,
            t.c_lflag & ECHO != 0,
            t.c_cc[VERASE],
            t.c_cc[VKILL],
            t.c_cc[VEOF],
        )
    };
    if !icanon {
        let canon_buffered = {
            let canon = CANON_STATE.lock();
            canon.ready_len.saturating_add(canon.edit_len)
        };
        let avail = canon_buffered.saturating_add(drivers::keyboard_available());
        return (avail, avail > 0);
    }
    pump_canonical_input_if_needed(echo, verase, vkill, veof);
    let canon = CANON_STATE.lock();
    (canon.ready_len, canon.ready_len > 0 || canon.pending_eof)
}

/// Return whether console stdin is currently readable by `read(2)` (used by
/// `poll(2)` and `epoll_wait(2)` for `POLLIN`/`EPOLLIN`).
pub fn console_input_ready() -> bool {
    console_input_status().1
}

/// Return the number of bytes immediately readable from console stdin (used by
/// `ioctl(FIONREAD)`).
pub fn console_bytes_readable() -> usize {
    console_input_status().0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn termios_wire_layout_and_defaults_roundtrip() {
        let def = ConsoleTermios::posix_default();
        let bytes = def.to_bytes();
        assert_eq!(bytes.len(), TERMIOS_SIZE);
        let parsed = ConsoleTermios::from_bytes(&bytes);
        assert_eq!(parsed, def);
        assert_ne!(parsed.c_iflag & ICRNL, 0);
        assert_ne!(parsed.c_lflag & ISIG, 0);
        assert_ne!(parsed.c_lflag & ICANON, 0);
        assert_eq!(parsed.c_cc[VINTR], 0x03);
        assert_eq!(parsed.c_cc[VQUIT], 0x1C);
        assert_eq!(parsed.c_cc[VSUSP], 0x1A);
    }

    #[test]
    fn termios_36_byte_and_termios2_44_byte_linux_uapi_layout() {
        assert_eq!(TERMIOS_SIZE, 36);
        assert_eq!(TERMIOS2_SIZE, 44);
        let def = ConsoleTermios::posix_default();
        let t2 = def.to_termios2_bytes();
        assert_eq!(t2.len(), 44);
        assert_eq!(&t2[..36], &def.to_bytes()[..36]);
        let parsed = ConsoleTermios::from_termios2_bytes(&t2);
        assert_eq!(parsed, def);
    }

    #[test]
    fn rx_irq_classifier_latches_job_control_signals_and_translates_cr() {
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let saved = get_termios_bytes();
        let def = ConsoleTermios::posix_default().to_bytes();
        set_termios_bytes(&def, false);
        PENDING_TTY_SIGNALS.store(0, Ordering::SeqCst);

        assert_eq!(on_rx_byte_irq(b'\r'), RxAction::Data(b'\n'));
        assert_eq!(on_rx_byte_irq(b'a'), RxAction::Data(b'a'));
        assert_eq!(on_rx_byte_irq(0x03), RxAction::Signal);
        assert_eq!(on_rx_byte_irq(0x1A), RxAction::Signal);
        assert_eq!(on_rx_byte_irq(0x1C), RxAction::Signal);
        let latched = PENDING_TTY_SIGNALS.swap(0, Ordering::SeqCst);
        assert_eq!(latched, LATCH_SIGINT | LATCH_SIGTSTP | LATCH_SIGQUIT);

        // Disabling ISIG and ICRNL passes control bytes and CR through verbatim.
        let mut raw = ConsoleTermios::posix_default();
        raw.c_lflag &= !ISIG;
        raw.c_iflag &= !ICRNL;
        set_termios_bytes(&raw.to_bytes(), false);
        assert_eq!(on_rx_byte_irq(0x03), RxAction::Data(0x03));
        assert_eq!(on_rx_byte_irq(0x1A), RxAction::Data(0x1A));
        assert_eq!(on_rx_byte_irq(b'\r'), RxAction::Data(b'\r'));
        assert_eq!(PENDING_TTY_SIGNALS.load(Ordering::SeqCst), 0);

        set_termios_bytes(&saved, false);
    }

    #[test]
    fn canonical_line_discipline_handles_erase_kill_nl_and_eof() {
        let mut canon = CanonState::new();
        for &b in b"abx" {
            canon.feed_byte(b, 0x7f, 0x15, 0x04);
        }
        canon.feed_byte(0x7f, 0x7f, 0x15, 0x04); // erase 'x'
        canon.feed_byte(b'c', 0x7f, 0x15, 0x04);
        let mut out = [0u8; 16];
        assert_eq!(canon.peek_ready(&mut out), 0); // not yet newline-terminated
        canon.feed_byte(b'\n', 0x7f, 0x15, 0x04);
        assert_eq!(canon.peek_ready(&mut out), 4);
        assert_eq!(&out[..4], b"abc\n");
        canon.consume_ready(4);
        assert_eq!(canon.peek_ready(&mut out), 0);

        // VKILL discards partial line; VEOF on empty line sets pending_eof.
        canon.feed_byte(b'z', 0x7f, 0x15, 0x04);
        canon.feed_byte(0x15, 0x7f, 0x15, 0x04);
        canon.feed_byte(0x04, 0x7f, 0x15, 0x04);
        assert!(canon.pending_eof);

        // Exercise the actual canonical transaction with echo disabled.
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        let saved = get_termios_bytes();
        let mut settings = ConsoleTermios::posix_default();
        settings.c_lflag &= !ECHO;
        set_termios_bytes(&settings.to_bytes(), true);
        for &byte in b"x\n" {
            assert!(drivers::keyboard::push_char(byte));
        }
        assert_eq!(
            console_read_with_commit(&mut out, |bytes| {
                assert_eq!(bytes, b"x\n");
                assert!(drivers::keyboard::try_begin_read(None).is_none());
                assert!(CANON_STATE.try_lock().is_some());
                Err(())
            }),
            Err(())
        );
        assert_eq!(
            console_read_with_commit(&mut out, |bytes| {
                assert_eq!(bytes, b"x\n");
                flush_console_input();
                for &byte in b"y\n" {
                    assert!(drivers::keyboard::push_char(byte));
                }
                Ok::<_, ()>(())
            }),
            Ok(ConsoleReadOutcome::Ready(2))
        );
        assert_eq!(
            console_read_with_commit(&mut out, |bytes| {
                assert_eq!(bytes, b"y\n");
                Ok::<_, ()>(())
            }),
            Ok(ConsoleReadOutcome::Ready(2))
        );
        set_termios_bytes(&saved, true);
    }

    #[test]
    fn canonical_console_poll_epoll_and_fionread_match_line_buffer() {
        let _guard = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        if !compliance::is_policy_initialized() {
            let _ = compliance::init_policy_surface(
                compliance::HardeningProfile::Balanced,
                compliance::ProfileSource::Default,
            );
        }
        struct RestoreConsoleOwner {
            prev_ring3: bool,
            prev_pid: Option<crate::process::ProcessId>,
            pid: crate::process::ProcessId,
            job: crate::process::JobGroup,
            pcb: crate::process::ProcessArc,
        }
        impl Drop for RestoreConsoleOwner {
            fn drop(&mut self) {
                let _ = crate::process::console_tty_release_session(self.job);
                crate::process::set_current_pid(self.prev_pid);
                crate::process::remove_process_for_test(self.pid, &self.pcb);
                crate::process::set_ring3_init_active(self.prev_ring3);
            }
        }
        let [pid] = crate::process::reserve_test_pids::<1>();
        let pcb = crate::process::Process::try_new_pcb(
            pid,
            0,
            crate::process::ProcessNameSnapshot::from_parts("tty-poll-test", ""),
            1,
        )
        .expect("create tty test pcb");
        let job = {
            let p = pcb.lock();
            p.thread_group.set_has_ctty(true);
            p.thread_group.job()
        };
        let prev_ring3 = crate::process::ring3_init_active();
        let prev_pid = crate::process::current_pid();
        crate::process::insert_process_for_test(pid, alloc::sync::Arc::clone(&pcb));
        crate::process::set_current_pid(Some(pid));
        crate::process::set_ring3_init_active(true);
        let _ = crate::process::console_tty_attach(job, true, true);
        let _restore_console = RestoreConsoleOwner {
            prev_ring3,
            prev_pid,
            pid,
            job,
            pcb,
        };
        let saved = get_termios_bytes();
        let mut settings = ConsoleTermios::posix_default();
        settings.c_lflag &= !ECHO;
        set_termios_bytes(&settings.to_bytes(), true);
        flush_console_input();

        // Case 1 (#442 kc-events-tty-9): partial line without newline must NOT
        // report readable in canonical mode.
        for &b in b"abc" {
            assert!(drivers::keyboard::push_char(b));
        }
        assert!(!console_input_ready());
        assert_eq!(console_bytes_readable(), 0);
        assert_eq!(
            crate::epoll::probe_epoll_target(
                &crate::epoll::EpollTarget::Console {
                    readable: true,
                    writable: false,
                },
                crate::epoll::EPOLL_MAX_DEPTH,
            ) & crate::epoll::EPOLLIN,
            0
        );

        // Completing the line with '\n' makes all 4 bytes immediately ready.
        assert!(drivers::keyboard::push_char(b'\n'));
        assert!(console_input_ready());
        assert_eq!(console_bytes_readable(), 4);
        assert_ne!(
            crate::epoll::probe_epoll_target(
                &crate::epoll::EpollTarget::Console {
                    readable: true,
                    writable: false,
                },
                crate::epoll::EPOLL_MAX_DEPTH,
            ) & crate::epoll::EPOLLIN,
            0
        );

        // Case 2 (#442 kc-events-tty-9): reading 1 byte leaves "bc\n" in
        // CANON_STATE.ready while keyboard ring is empty; poll/epoll/FIONREAD
        // must still report ready with 3 bytes remaining.
        let mut one = [0u8; 1];
        assert_eq!(
            console_read_with_commit(&mut one, |bytes| {
                assert_eq!(bytes, b"a");
                Ok::<_, ()>(())
            }),
            Ok(ConsoleReadOutcome::Ready(1))
        );
        assert_eq!(drivers::keyboard_available(), 0);
        assert!(console_input_ready());
        assert_eq!(console_bytes_readable(), 3);
        assert_ne!(
            crate::epoll::probe_epoll_target(
                &crate::epoll::EpollTarget::Console {
                    readable: true,
                    writable: false,
                },
                crate::epoll::EPOLL_MAX_DEPTH,
            ) & crate::epoll::EPOLLIN,
            0
        );

        // Drain the rest of the line -> no longer ready.
        let mut rest = [0u8; 8];
        assert_eq!(
            console_read_with_commit(&mut rest, |bytes| {
                assert_eq!(bytes, b"bc\n");
                Ok::<_, ()>(())
            }),
            Ok(ConsoleReadOutcome::Ready(3))
        );
        assert!(!console_input_ready());
        assert_eq!(console_bytes_readable(), 0);

        // Pending VEOF on empty line: poll/epoll ready (to deliver 0-byte EOF),
        // FIONREAD = 0 bytes.
        assert!(drivers::keyboard::push_char(0x04));
        assert!(console_input_ready());
        assert_eq!(console_bytes_readable(), 0);
        assert_eq!(
            console_read_with_commit(&mut rest, |_| Ok::<_, ()>(())),
            Ok(ConsoleReadOutcome::Ready(0))
        );
        assert!(!console_input_ready());

        // Non-flushing ICANON -> !ICANON transition preserves partial bytes
        // already pumped into CANON_STATE by poll/epoll and makes them
        // immediately readable in raw mode (plus io_uring probe agrees).
        for &b in b"xy" {
            assert!(drivers::keyboard::push_char(b));
        }
        assert!(!console_input_ready());
        assert_eq!(drivers::keyboard_available(), 0);
        settings.c_lflag &= !ICANON;
        set_termios_bytes(&settings.to_bytes(), false);
        assert!(console_input_ready());
        assert_eq!(console_bytes_readable(), 2);
        let mut raw_out = [0u8; 8];
        // EFAULT rollback on promoted raw bytes preserves the queue intact.
        assert_eq!(
            console_read_with_commit(&mut raw_out, |bytes| {
                assert_eq!(bytes, b"xy");
                Err(())
            }),
            Err(())
        );
        assert_eq!(
            console_read_with_commit(&mut raw_out, |bytes| {
                assert_eq!(bytes, b"xy");
                Ok::<_, ()>(())
            }),
            Ok(ConsoleReadOutcome::Ready(2))
        );
        assert!(!console_input_ready());

        // Non-canonical mode also reports fresh raw bytes immediately.
        assert!(drivers::keyboard::push_char(b'z'));
        assert!(console_input_ready());
        assert_eq!(console_bytes_readable(), 1);

        flush_console_input();
        set_termios_bytes(&saved, true);
    }

    /// Regression test for PR #511: `deliver_latched_signals_after_hangup` must
    /// suppress `LATCH_SIGTSTP` while delivering `SIGINT` and `SIGQUIT`.
    #[test]
    fn deliver_latched_signals_after_hangup_drops_sigtstp_and_delivers_sigint_sigquit() {
        use crate::signal::Signal;
        use alloc::sync::Arc;

        let _cpu_lock = crate::HOSTED_CPU_CONTEXT_TEST_LOCK.lock();
        mm::publish_heap_budgets();

        let [pid] = crate::process::reserve_test_pids::<1>();
        let pcb = crate::process::Process::try_new_pcb(
            pid,
            1,
            crate::process::ProcessNameSnapshot::from_parts("tty-hup", ""),
            120,
        )
        .expect("tty-hup pcb");
        let job = {
            let mut p = pcb.lock();
            p.pid = pid;
            p.tgid = pid;
            p.state = crate::process::ProcessState::Running;
            p.blocked |= Signal::SIGINT.bit() | Signal::SIGQUIT.bit() | Signal::SIGTSTP.bit();
            p.thread_group.job()
        };
        {
            let mut table = crate::process::PROCESS_TABLE.lock();
            let prev = table[pid].replace(Arc::clone(&pcb));
            drop(prev);
        }
        struct Cleanup(crate::process::ProcessId, crate::process::ProcessArc);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::process::remove_process_for_test(self.0, &self.1);
            }
        }
        let _cleanup = Cleanup(pid, Arc::clone(&pcb));

        deliver_latched_signals_after_hangup(job, LATCH_SIGINT | LATCH_SIGQUIT | LATCH_SIGTSTP);

        let pending = pcb.lock().pending_bits();
        assert_ne!(
            pending & Signal::SIGINT.bit(),
            0,
            "SIGINT must be delivered after hangup"
        );
        assert_ne!(
            pending & Signal::SIGQUIT.bit(),
            0,
            "SIGQUIT must be delivered after hangup"
        );
        assert_eq!(
            pending & Signal::SIGTSTP.bit(),
            0,
            "SIGTSTP must be suppressed by deliver_latched_signals_after_hangup"
        );
    }
}

#[cfg(test)]
#[path = "regression_tests/serial_console_tty.rs"]
mod serial_console_tty_regression_tests;
