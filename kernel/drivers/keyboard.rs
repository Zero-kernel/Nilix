//! Keyboard Input Driver for Zero-OS
//!
//! This module provides:
//! - PS/2 Set 1 scancode to ASCII translation
//! - Ring buffer for keyboard input
//! - Thread-safe access from interrupt handler and syscall context
//!
//! # Architecture
//!
//! ```text
//! +-------------------+     +----------------+     +-------------+
//! | Keyboard IRQ (33) | --> | push_scancode  | --> | Ring Buffer |
//! +-------------------+     +----------------+     +-------------+
//!                                                        |
//!                                                        v
//!                           +----------------+     +-------------+
//!                           | sys_read(fd=0) | <-- | read_buf    |
//!                           +----------------+     +-------------+
//! ```
//!
//! # Usage
//!
//! ```rust,ignore
//! // In keyboard interrupt handler:
//! keyboard::push_scancode(scancode);
//!
//! // In sys_read for stdin:
//! let bytes_read = keyboard::read_buf(&mut buffer);
//! ```

use core::sync::atomic::{AtomicU64, Ordering};
use lazy_static::lazy_static;
use spin::Mutex;

/// Ring buffer capacity (increased to handle burst input)
const BUFFER_SIZE: usize = 1024;

/// Keyboard input ring buffer
///
/// A simple circular buffer optimized for single-producer (IRQ) and
/// single-consumer (syscall) access patterns.
pub struct KeyboardBuffer {
    /// Character buffer
    buffer: [u8; BUFFER_SIZE],
    /// Read position (consumer index)
    read_pos: usize,
    /// Write position (producer index)
    write_pos: usize,
    /// Number of characters in buffer
    count: usize,
    /// Characters rejected because the bounded input ring was full.
    dropped: u64,
    /// Consumer generation, advanced by every operation that
    /// removes bytes. Producers only append and never move `read_pos`, so an
    /// unchanged generation proves a previously peeked prefix is still the
    /// front of the ring.
    consumed: u64,
    /// Exclusive reservation of the head, independent of the IRQ ring lock.
    reader: bool,
    /// A single console wake hook, coalesced like a keyboard IRQ.
    on_release: Option<fn()>,
    /// Shift key state (true if pressed)
    shift_pressed: bool,
    /// Ctrl key state (true if pressed)
    ctrl_pressed: bool,
    /// Caps Lock state (true if active)
    caps_lock: bool,
}

impl KeyboardBuffer {
    /// Create a new empty keyboard buffer
    const fn new() -> Self {
        Self {
            buffer: [0; BUFFER_SIZE],
            read_pos: 0,
            write_pos: 0,
            count: 0,
            dropped: 0,
            consumed: 0,
            reader: false,
            on_release: None,
            shift_pressed: false,
            ctrl_pressed: false,
            caps_lock: false,
        }
    }

    /// Check if buffer is empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Check if buffer is full
    #[inline]
    pub fn is_full(&self) -> bool {
        self.count >= BUFFER_SIZE
    }

    /// Get number of available characters
    #[inline]
    pub fn available(&self) -> usize {
        self.count
    }

    /// Number of input characters dropped due to a full ring.
    #[inline]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Push a character into the buffer
    ///
    /// Returns true if character was added, false if buffer is full.
    fn push(&mut self, ch: u8) -> bool {
        if self.is_full() {
            return false;
        }
        self.buffer[self.write_pos] = ch;
        self.write_pos = (self.write_pos + 1) % BUFFER_SIZE;
        self.count += 1;
        true
    }

    /// Pop a character from the buffer
    ///
    /// Returns None if buffer is empty.
    fn pop(&mut self) -> Option<u8> {
        if self.is_empty() {
            return None;
        }
        let ch = self.buffer[self.read_pos];
        self.read_pos = (self.read_pos + 1) % BUFFER_SIZE;
        self.count -= 1;
        self.consumed = self.consumed.wrapping_add(1);
        Some(ch)
    }

    /// Read multiple characters into a buffer
    ///
    /// Returns the number of bytes read.
    fn read(&mut self, buf: &mut [u8]) -> usize {
        let mut count = 0;
        for byte in buf.iter_mut() {
            match self.pop() {
                Some(ch) => {
                    *byte = ch;
                    count += 1;
                }
                None => break,
            }
        }
        count
    }

    /// Copy buffered bytes without advancing the consumer cursor.
    fn peek(&self, buf: &mut [u8]) -> usize {
        let to_read = core::cmp::min(buf.len(), self.count);
        let mut pos = self.read_pos;
        for byte in buf.iter_mut().take(to_read) {
            *byte = self.buffer[pos];
            pos = (pos + 1) % BUFFER_SIZE;
        }
        to_read
    }

    /// Commit a previously peeked prefix while the buffer lock is held.
    fn consume(&mut self, count: usize) {
        debug_assert!(count <= self.count);
        let count = count.min(self.count);
        self.read_pos = (self.read_pos + count) % BUFFER_SIZE;
        self.count -= count;
        self.consumed = self.consumed.wrapping_add(1);
    }

    /// Peek like [`Self::peek`] and return the consumer generation
    /// that [`Self::consume_if_generation`] later validates.
    fn peek_with_generation(&self, buf: &mut [u8]) -> (usize, u64) {
        (self.peek(buf), self.consumed)
    }

    /// Consume a prefix peeked at `generation` only if no other
    /// reader removed bytes in between. Returns whether the prefix was taken.
    fn consume_if_generation(&mut self, count: usize, generation: u64) -> bool {
        if self.consumed != generation {
            return false;
        }
        self.consume(count);
        true
    }

    /// Drop all buffered input.
    fn clear(&mut self) {
        self.read_pos = 0;
        self.write_pos = 0;
        self.count = 0;
        self.consumed = self.consumed.wrapping_add(1);
    }

    /// Process a PS/2 Set 1 scancode
    ///
    /// Handles key press/release, modifier state, and character conversion.
    fn process_scancode(&mut self, scancode: u8) {
        // Check for key release (bit 7 set)
        let released = scancode & 0x80 != 0;
        let scancode = scancode & 0x7F; // Clear release bit

        // Handle modifier keys
        match scancode {
            // Left/Right Shift
            0x2A | 0x36 => {
                self.shift_pressed = !released;
                return;
            }
            // Left/Right Ctrl
            0x1D => {
                self.ctrl_pressed = !released;
                return;
            }
            // Caps Lock (toggle on press only)
            0x3A => {
                if !released {
                    self.caps_lock = !self.caps_lock;
                }
                return;
            }
            _ => {}
        }

        // Only process key presses, not releases
        if released {
            return;
        }

        if let Some(ch) = self.scancode_to_ascii(scancode, self.shift_pressed, self.ctrl_pressed) {
            if !self.push(ch) {
                // Retain explicit loss telemetry for every input
                // path, including control characters, instead of silently
                // discarding a keystroke when the bounded ring is full.
                self.dropped = self.dropped.saturating_add(1);
            }
        }
    }

    /// Convert PS/2 Set 1 scancode to ASCII character
    ///
    /// Returns None for non-printable keys (function keys, arrows, etc.)
    fn scancode_to_ascii(&self, scancode: u8, shift: bool, ctrl: bool) -> Option<u8> {
        // PS/2 Set 1 scancode to ASCII mapping
        // Layout: US QWERTY
        static SCANCODE_ASCII: [u8; 128] = [
            0, 0x1B, // 0x00: None, 0x01: Escape
            b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8', b'9',
            b'0', // 0x02-0x0B: Number row
            b'-', b'=', 0x08,  // 0x0C: -, 0x0D: =, 0x0E: Backspace
            b'\t', // 0x0F: Tab
            b'q', b'w', b'e', b'r', b't', b'y', b'u', b'i', b'o',
            b'p', // 0x10-0x19: QWERTY row
            b'[', b']', b'\n', // 0x1A: [, 0x1B: ], 0x1C: Enter
            0,     // 0x1D: Left Ctrl (modifier)
            b'a', b's', b'd', b'f', b'g', b'h', b'j', b'k', b'l', // 0x1E-0x26: ASDF row
            b';', b'\'', b'`', // 0x27: ;, 0x28: ', 0x29: `
            0,    // 0x2A: Left Shift (modifier)
            b'\\', b'z', b'x', b'c', b'v', b'b', b'n', b'm', // 0x2B-0x32: ZXCV row
            b',', b'.', b'/', // 0x33: ,, 0x34: ., 0x35: /
            0,    // 0x36: Right Shift (modifier)
            b'*', // 0x37: Keypad *
            0,    // 0x38: Left Alt
            b' ', // 0x39: Space
            0,    // 0x3A: Caps Lock (modifier)
            // 0x3B-0x44: F1-F10 (non-printable)
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x45-0x46: Num Lock, Scroll Lock
            0, 0, // 0x47-0x53: Keypad and arrows (non-printable in this simple impl)
            0, 0, 0, b'-', 0, 0, 0, b'+', 0, 0, 0, 0, 0, // Rest: not mapped
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];

        // Shifted characters mapping
        static SCANCODE_ASCII_SHIFT: [u8; 128] = [
            0, 0x1B, // 0x00: None, 0x01: Escape
            b'!', b'@', b'#', b'$', b'%', b'^', b'&', b'*', b'(', b')', // Shifted numbers
            b'_', b'+', 0x08,  // 0x0C: _, 0x0D: +, 0x0E: Backspace
            b'\t', // 0x0F: Tab
            b'Q', b'W', b'E', b'R', b'T', b'Y', b'U', b'I', b'O', b'P', // Shifted QWERTY
            b'{', b'}', b'\n', // 0x1A: {, 0x1B: }, 0x1C: Enter
            0,     // 0x1D: Left Ctrl
            b'A', b'S', b'D', b'F', b'G', b'H', b'J', b'K', b'L', // Shifted ASDF
            b':', b'"', b'~', // 0x27: :, 0x28: ", 0x29: ~
            0,    // 0x2A: Left Shift
            b'|', b'Z', b'X', b'C', b'V', b'B', b'N', b'M', // Shifted ZXCV
            b'<', b'>', b'?', // 0x33: <, 0x34: >, 0x35: ?
            0,    // 0x36: Right Shift
            b'*', // 0x37: Keypad *
            0,    // 0x38: Left Alt
            b' ', // 0x39: Space
            0,    // 0x3A: Caps Lock
            // 0x3B-0x44: F1-F10 (non-printable)
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // 0x45-0x46: Num Lock, Scroll Lock
            0, 0, // 0x47-0x53: Keypad and arrows
            0, 0, 0, b'-', 0, 0, 0, b'+', 0, 0, 0, 0, 0,
            // 0x54-0x7F: Rest not mapped (44 elements)
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];

        if scancode as usize >= SCANCODE_ASCII.len() {
            return None;
        }

        // Determine effective shift state (XOR with Caps Lock for letters)
        let use_shift = if self.is_letter_scancode(scancode) {
            shift ^ self.caps_lock
        } else {
            shift
        };

        let ch = if use_shift {
            SCANCODE_ASCII_SHIFT[scancode as usize]
        } else {
            SCANCODE_ASCII[scancode as usize]
        };

        match ch {
            0 => None,
            b'c' | b'C' if ctrl => Some(0x03), // ETX
            b'd' | b'D' if ctrl => Some(0x04), // EOT
            _ => Some(ch),
        }
    }

    /// Check if scancode corresponds to a letter key (affected by Caps Lock)
    fn is_letter_scancode(&self, scancode: u8) -> bool {
        matches!(
            scancode,
            0x10..=0x19 | // Q-P
            0x1E..=0x26 | // A-L
            0x2C..=0x32   // Z-M
        )
    }
}

lazy_static! {
    /// Global keyboard input buffer
    ///
    /// Protected by a spin lock for IRQ-safe access. Access it only through
    /// [`with_buffer`].
    static ref KEYBOARD_BUFFER: Mutex<KeyboardBuffer> = Mutex::new(KeyboardBuffer::new());
}

/// The only way to touch `KEYBOARD_BUFFER`.
///
/// The keyboard and serial IRQ handlers spin on this lock. That is sound on SMP
/// only if every holder runs with IRQs masked on its own CPU and does bounded,
/// non-faulting work. The closure receives only the ring (copying at most
/// `BUFFER_SIZE` kernel bytes). User copyout always runs after the guard is
/// dropped and IRQs are restored (see [`read_buf_with_commit`]). Before this,
/// `read_buf_with_commit` ran `copy_to_user` under the lock, so an IRQ handler
/// on another CPU could spin for as long as a user page fault took.
#[inline]
fn with_buffer<R>(f: impl FnOnce(&mut KeyboardBuffer) -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(|| f(&mut KEYBOARD_BUFFER.lock()))
    }
    #[cfg(not(target_os = "none"))]
    {
        f(&mut KEYBOARD_BUFFER.lock())
    }
}

/// A nonblocking reservation for one raw or canonical read. No ring guard
/// survives a method call. A copyout may fault, yield, or run concurrently
/// with an input flush. Other consumers must never spin waiting for it.
pub struct KeyboardReader {
    _private: (),
}

/// Queue the shared stdin wake hook on contention, under the same lock as
/// release. A nonblocking device reader passes None and cannot erase a wake.
pub fn try_begin_read(wake_stdin: Option<fn()>) -> Option<KeyboardReader> {
    with_buffer(|buffer| {
        if buffer.reader {
            buffer.on_release = buffer.on_release.or(wake_stdin);
            return None;
        }
        buffer.reader = true;
        Some(KeyboardReader { _private: () })
    })
}

impl Drop for KeyboardReader {
    fn drop(&mut self) {
        let wake = with_buffer(|buffer| {
            buffer.reader = false;
            buffer.on_release.take()
        });
        if let Some(wake) = wake {
            wake();
        }
    }
}

impl KeyboardReader {
    pub fn read_char(&mut self) -> Option<u8> {
        with_buffer(|buffer| buffer.pop())
    }

    /// Producers only append. A flush invalidates the generation and has
    /// already discarded the copied prefix, so leave post-flush input alone.
    pub fn read_buf_with_commit<E>(
        &mut self,
        buf: &mut [u8],
        commit: impl FnOnce(&[u8]) -> Result<(), E>,
    ) -> Result<usize, E> {
        let (count, generation) = with_buffer(|buffer| buffer.peek_with_generation(buf));
        if count != 0 {
            commit(&buf[..count])?;
            with_buffer(|buffer| buffer.consume_if_generation(count, generation));
        }
        Ok(count)
    }
}

/// Counter for dropped bytes due to buffer full or lock contention
static DROPPED_BYTES: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// Public API
// ============================================================================

/// Process a keyboard scancode from the interrupt handler
///
/// This function is called from the keyboard IRQ handler (IRQ 1).
/// It decodes the PS/2 Set 1 scancode and pushes any resulting
/// character into the keyboard buffer.
///
/// Uses a blocking lock, which is safe because every holder goes through
/// [`with_buffer`]: IRQs are masked on the holder's CPU and the critical section
/// is a bounded ring operation with no user copyout.
///
/// # Arguments
///
/// * `scancode` - Raw PS/2 Set 1 scancode from port 0x60
/// Suppressed when the active VT keyboard mode is `K_OFF` (`KDSKBMODE`).
/// Evdev input and serial console input remain active while PS/2 console
/// scancode-to-ASCII translation is muted.
/// Linux console keyboard modes shared between `KDGKBMODE`/`KDSKBMODE` and IRQ decoding.
pub const KB_MODE_XLATE: i32 = 1;
pub const KB_MODE_UNICODE: i32 = 3;
pub const KB_MODE_OFF: i32 = 4;

/// Single source of truth for the active VT keyboard mode (`KDSKBMODE`/`KDGKBMODE`).
/// Updated exclusively under `KEYBOARD_BUFFER` so SMP callers never observe a
/// mismatch between `KDGKBMODE` and keyboard-to-console translation.
static CONSOLE_KB_MODE: core::sync::atomic::AtomicI32 =
    core::sync::atomic::AtomicI32::new(KB_MODE_XLATE);

/// Update the active VT keyboard mode atomically under `KEYBOARD_BUFFER` and
/// clear transient held modifiers (`shift_pressed`, `ctrl_pressed`) so releasing
/// modifiers while in `K_OFF` cannot leave them stuck on return to `K_XLATE`.
#[inline]
pub fn set_console_kb_mode(mode: i32) {
    with_buffer(|buffer| {
        CONSOLE_KB_MODE.store(mode, Ordering::Release);
        buffer.shift_pressed = false;
        buffer.ctrl_pressed = false;
    });
}

/// Read the active VT keyboard mode (`KDGKBMODE`).
#[inline]
pub fn console_kb_mode() -> i32 {
    CONSOLE_KB_MODE.load(Ordering::Acquire)
}

/// Enable or disable PS/2 scancode-to-console ASCII translation (`K_OFF`).
#[inline]
pub fn set_console_translation_off(off: bool) {
    set_console_kb_mode(if off { KB_MODE_OFF } else { KB_MODE_XLATE });
}

/// Returns true when PS/2 scancode-to-console translation is muted (`K_OFF`).
#[inline]
pub fn is_console_translation_off() -> bool {
    CONSOLE_KB_MODE.load(Ordering::Acquire) == KB_MODE_OFF
}

#[inline]
pub fn push_scancode(scancode: u8) {
    if CONSOLE_KB_MODE.load(Ordering::Acquire) == KB_MODE_OFF {
        return;
    }
    // IRQ exclusion stays explicit at the API boundary (in
    // `with_buffer`). Hardware enters with IF=0, but callers/tests may invoke
    // this helper from a soft-interrupt path where that is not guaranteed.
    with_buffer(|buffer| {
        if CONSOLE_KB_MODE.load(Ordering::Acquire) != KB_MODE_OFF {
            buffer.process_scancode(scancode);
        }
    });
}

/// Apply the console layout to a USB key press without changing PS/2 held
/// modifiers. Serialize translation with mode changes, independently of evdev.
#[inline]
pub(crate) fn push_usb_key(scancode: u8, shift: bool, ctrl: bool) {
    let overflow = with_buffer(|buffer| {
        if is_console_translation_off() {
            return false;
        }
        let Some(ch) = buffer.scancode_to_ascii(scancode, shift, ctrl) else {
            return false;
        };
        !buffer.push(ch)
    });
    if overflow {
        DROPPED_BYTES.fetch_add(1, Ordering::Relaxed);
    }
}

/// Toggle the shared console Caps Lock state on a USB HID Caps Lock key-down
/// transition, respecting `K_OFF` translation suppression.
#[inline]
pub(crate) fn toggle_usb_caps_lock() {
    with_buffer(|buffer| {
        if !is_console_translation_off() {
            buffer.caps_lock = !buffer.caps_lock;
        }
    });
}

/// Push a raw ASCII character directly into the keyboard buffer
///
/// This function is called from the serial IRQ handler (IRQ 4)
/// for `-nographic` mode input. The character is already ASCII,
/// no scancode conversion is needed.
///
/// Uses a blocking lock; see [`push_scancode`] for why that is bounded.
///
/// # Arguments
///
/// * `ch` - ASCII character to push
///
/// # Returns
///
/// `true` if character was pushed, `false` if buffer full
#[inline]
pub fn push_char(ch: u8) -> bool {
    let pushed = with_buffer(|buffer| buffer.push(ch));
    if !pushed {
        DROPPED_BYTES.fetch_add(1, Ordering::Relaxed);
    }
    pushed
}

/// Read characters from the keyboard buffer
///
/// Non-blocking: returns immediately with 0 if no input available.
///
/// # Arguments
///
/// * `buf` - Destination buffer for keyboard input
///
/// # Returns
///
/// Number of bytes read (0 if buffer empty)
///
/// # Note
///
/// Interrupts are disabled while holding the buffer lock to prevent
/// deadlock with the keyboard/serial interrupt handlers.
pub fn read_buf(buf: &mut [u8]) -> usize {
    with_buffer(|buffer| if buffer.reader { 0 } else { buffer.read(buf) })
}

/// Nonblocking transactional read. A busy prefix is unavailable. Device
/// callers that distinguish contention from EOF use try_begin_read directly.
pub fn read_buf_with_commit<E, F>(buf: &mut [u8], commit: F) -> Result<usize, E>
where
    F: FnOnce(&[u8]) -> Result<(), E>,
{
    let Some(mut reader) = try_begin_read(None) else {
        return Ok(0);
    };
    reader.read_buf_with_commit(buf, commit)
}

/// Read a single character from the keyboard buffer
///
/// Non-blocking: returns None if no input available.
///
/// # Returns
///
/// The next character, or None if buffer empty
pub fn read_char() -> Option<u8> {
    with_buffer(|buffer| if buffer.reader { None } else { buffer.pop() })
}

/// Check if keyboard input is available
///
/// # Returns
///
/// true if there is at least one character in the buffer
pub fn has_input() -> bool {
    with_buffer(|buffer| !buffer.is_empty())
}

/// Get number of characters available in the buffer
pub fn available() -> usize {
    with_buffer(|buffer| buffer.available())
}

/// Clear all buffered keyboard input
///
/// Useful for flushing stale input after mode switches.
pub fn clear() {
    with_buffer(|buffer| buffer.clear())
}

/// Get number of characters dropped due to buffer full or lock contention
///
/// Useful for debugging input issues.
pub fn dropped_count() -> u64 {
    DROPPED_BYTES.load(Ordering::Relaxed)
}

/// Try to pop a character from the buffer (non-blocking).
/// Returns `None` if no character is available.
pub fn try_pop_char() -> Option<u8> {
    read_char()
}

// ============================================================================
// PS/2 Auxiliary Mouse Driver (i8042 IRQ12) & Unified Pointer Ring
// ============================================================================

/// Decoded relative mouse motion/button packet shared by PS/2 and USB HID mice.
/// Carries full signed 9-bit PS/2 deltas (`-256..=255`) without 8-bit truncation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MousePacket {
    /// Bit 0 = left, bit 1 = right, bit 2 = middle.
    pub buttons: u8,
    pub dx: i16,
    pub dy: i16,
    pub wheel: i8,
}

const MOUSE_RING_SIZE: usize = 256;

struct MouseRing {
    buf: [MousePacket; MOUSE_RING_SIZE],
    read_pos: usize,
    write_pos: usize,
    count: usize,
    // 3-byte PS/2 packet assembly state
    phase: u8,
    raw: [u8; 3],
}

impl MouseRing {
    const fn new() -> Self {
        Self {
            buf: [MousePacket {
                buttons: 0,
                dx: 0,
                dy: 0,
                wheel: 0,
            }; MOUSE_RING_SIZE],
            read_pos: 0,
            write_pos: 0,
            count: 0,
            phase: 0,
            raw: [0; 3],
        }
    }

    fn push(&mut self, pkt: MousePacket) {
        if self.count >= MOUSE_RING_SIZE {
            // Drop oldest to keep pointer responsive.
            self.read_pos = (self.read_pos + 1) % MOUSE_RING_SIZE;
            self.count -= 1;
        }
        self.buf[self.write_pos] = pkt;
        self.write_pos = (self.write_pos + 1) % MOUSE_RING_SIZE;
        self.count += 1;
    }

    fn pop(&mut self) -> Option<MousePacket> {
        if self.count == 0 {
            return None;
        }
        let pkt = self.buf[self.read_pos];
        self.read_pos = (self.read_pos + 1) % MOUSE_RING_SIZE;
        self.count -= 1;
        Some(pkt)
    }
}

static MOUSE_RING: Mutex<MouseRing> = Mutex::new(MouseRing::new());

/// Run `f` while holding `MOUSE_RING` with local hardware interrupts disabled,
/// preventing IRQ12 (PS/2 aux) or xHCI MSI handlers on the same CPU from
/// contending with process-context readers/writers and dropping raw PS/2 bytes.
#[inline]
fn with_mouse_ring<R>(f: impl FnOnce(&mut MouseRing) -> R) -> R {
    #[cfg(target_os = "none")]
    {
        x86_64::instructions::interrupts::without_interrupts(|| f(&mut MOUSE_RING.lock()))
    }
    #[cfg(not(target_os = "none"))]
    {
        f(&mut MOUSE_RING.lock())
    }
}

/// Push a complete mouse packet (from USB HID or aggregated pointer state) into the
/// `/dev/input/mice` pointer ring (IRQ-safe non-blocking). Returns `true` if queued,
/// or `false` if `MOUSE_RING` was currently contended.
pub fn push_mouse_packet(pkt: MousePacket) -> bool {
    if let Some(mut ring) = MOUSE_RING.try_lock() {
        ring.push(pkt);
        true
    } else {
        false
    }
}

/// Push a complete mouse packet into `/dev/input/mice` from process context (IRQ-safe blocking lock).
pub fn push_mouse_packet_blocking(pkt: MousePacket) {
    with_mouse_ring(|ring| ring.push(pkt));
}

/// Latched when `push_ps2_mouse_byte()` drops a byte due to `MOUSE_RING`
/// contention so the next locked byte resets `phase = 0` and resyncs on bit 3.
static PS2_MOUSE_DESYNCED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Feed one raw PS/2 auxiliary byte from IRQ12; returns `Some(MousePacket)` when a 3-byte
/// packet completes.
pub fn push_ps2_mouse_byte(byte: u8) -> Option<MousePacket> {
    let Some(mut ring) = MOUSE_RING.try_lock() else {
        PS2_MOUSE_DESYNCED.store(true, Ordering::Release);
        return None;
    };
    if PS2_MOUSE_DESYNCED.swap(false, Ordering::AcqRel) {
        ring.phase = 0;
    }
    match ring.phase {
        0 => {
            // Byte 0 of a valid PS/2 mouse packet always has bit 3 == 1.
            if (byte & 0x08) == 0 {
                return None;
            }
            ring.raw[0] = byte;
            ring.phase = 1;
            None
        }
        1 => {
            ring.raw[1] = byte;
            ring.phase = 2;
            None
        }
        _ => {
            ring.raw[2] = byte;
            ring.phase = 0;
            let flags = ring.raw[0];
            // Discard packets with X/Y overflow bits set.
            if (flags & 0xC0) != 0 {
                return None;
            }
            let buttons = flags & 0x07;
            // PS/2 9-bit signed motion: byte 0 bit 4 is X sign, bit 5 is Y sign.
            let dx = i16::from(ring.raw[1]) - if (flags & 0x10) != 0 { 256 } else { 0 };
            let raw_y = i16::from(ring.raw[2]) - if (flags & 0x20) != 0 { 256 } else { 0 };
            // PS/2 Y-axis is positive-up; invert to standard screen/evdev positive-down.
            let dy = -raw_y;
            let pkt = MousePacket {
                buttons,
                dx,
                dy,
                wheel: 0,
            };
            Some(pkt)
        }
    }
}

/// Pop one mouse packet (non-blocking, IRQ-safe).
pub fn pop_mouse_packet() -> Option<MousePacket> {
    with_mouse_ring(|ring| ring.pop())
}

/// Returns `true` if at least one mouse packet is queued (IRQ-safe).
pub fn has_mouse_input() -> bool {
    with_mouse_ring(|ring| ring.count > 0)
}

/// Initialize the i8042 PS/2 auxiliary mouse port and enable IRQ12 streaming.
pub fn init_ps2_mouse() {
    #[cfg(target_os = "none")]
    {
        use x86_64::instructions::port::Port;
        x86_64::instructions::interrupts::without_interrupts(|| {
            let wait_input_clear = || {
                for _ in 0..10_000 {
                    let status = unsafe { Port::<u8>::new(0x64).read() };
                    if (status & 0x02) == 0 {
                        break;
                    }
                    core::hint::spin_loop();
                }
            };
            let wait_output_full = || {
                for _ in 0..10_000 {
                    let status = unsafe { Port::<u8>::new(0x64).read() };
                    if (status & 0x01) != 0 {
                        return true;
                    }
                    core::hint::spin_loop();
                }
                false
            };
            let drain_output = || {
                for _ in 0..64 {
                    let status = unsafe { Port::<u8>::new(0x64).read() };
                    if (status & 0x01) == 0 {
                        break;
                    }
                    let _ = unsafe { Port::<u8>::new(0x60).read() };
                }
            };
            let send_aux = |cmd: u8| {
                wait_input_clear();
                unsafe {
                    Port::<u8>::new(0x64).write(0xD4);
                }
                wait_input_clear();
                unsafe {
                    Port::<u8>::new(0x60).write(cmd);
                }
                if wait_output_full() {
                    let _ = unsafe { Port::<u8>::new(0x60).read() }; // consume ACK (0xFA)
                }
            };
            // Drain any stale controller bytes before programming i8042.
            drain_output();
            // 1. Enable auxiliary (PS/2 mouse) device
            wait_input_clear();
            unsafe {
                Port::<u8>::new(0x64).write(0xA8);
            }
            // 2. Clear mouse clock disable (bit 5) while keeping AUX IRQ12 (bit 1)
            // disabled during setup so probe ACKs do not latch a spurious IRQ12 edge.
            // Save the clean controller config byte before enabling mouse streaming
            // (0xF4) so step 4 never races a live mouse packet on port 0x60.
            let mut saved_status: Option<u8> = None;
            wait_input_clear();
            unsafe {
                Port::<u8>::new(0x64).write(0x20);
            }
            if wait_output_full() {
                let mut status = unsafe { Port::<u8>::new(0x60).read() };
                status &= !(0x02 | 0x20);
                saved_status = Some(status);
                wait_input_clear();
                unsafe {
                    Port::<u8>::new(0x64).write(0x60);
                }
                wait_input_clear();
                unsafe {
                    Port::<u8>::new(0x60).write(status);
                }
            }
            // 3. Set defaults (0xF6) and enable data reporting (0xF4), then drain ACKs.
            send_aux(0xF6);
            send_aux(0xF4);
            drain_output();
            // 4. Enable AUX IRQ12 (bit 1) using the pre-streaming config byte.
            if let Some(status) = saved_status {
                wait_input_clear();
                unsafe {
                    Port::<u8>::new(0x64).write(0x60);
                }
                wait_input_clear();
                unsafe {
                    Port::<u8>::new(0x60).write(status | 0x02);
                }
            }
            drain_output();
            MOUSE_RING.lock().phase = 0;
        });
    }
}

// Both the raw input and USB HID tests exercise the same console ring.
#[cfg(test)]
pub(crate) static CONSOLE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peek_is_zero_mutation_until_consume() {
        let mut buffer = KeyboardBuffer::new();
        assert!(buffer.push(b'a'));
        assert!(buffer.push(b'b'));
        assert!(buffer.push(b'c'));

        let initial_pos = buffer.read_pos;
        let initial_count = buffer.count;
        let mut first = [0u8; 2];
        assert_eq!(buffer.peek(&mut first), 2);
        assert_eq!(&first, b"ab");
        assert_eq!(buffer.read_pos, initial_pos);
        assert_eq!(buffer.count, initial_count);

        let mut retry = [0u8; 2];
        assert_eq!(buffer.peek(&mut retry), 2);
        assert_eq!(retry, first);
        buffer.consume(2);
        assert_eq!(buffer.count, 1);
        assert_eq!(buffer.pop(), Some(b'c'));
    }

    #[test]
    fn keyboard_commit_reserves_prefix_without_blocking_flush_or_another_reader() {
        let _console = CONSOLE_TEST_LOCK.lock();
        static WAKES: AtomicU64 = AtomicU64::new(0);
        fn wake() {
            assert!(try_begin_read(None).is_some());
            WAKES.store(1, Ordering::Release);
        }

        clear();
        assert!(push_char(b'a'));
        let mut buf = [0; 4];
        let failed = read_buf_with_commit(&mut buf, |bytes| {
            assert_eq!(bytes, b"a");
            assert!(try_begin_read(Some(wake)).is_none());
            assert!(try_begin_read(None).is_none());
            assert_eq!(read_char(), None);
            assert_eq!(read_buf(&mut [0; 1]), 0);
            assert!(push_char(b'b'));
            Err(())
        });
        assert_eq!(failed, Err(()));
        assert_eq!(WAKES.load(Ordering::Acquire), 1);
        let result = read_buf_with_commit(&mut buf, |bytes| {
            assert_eq!(bytes, b"ab");
            clear();
            assert!(push_char(b'c'));
            Ok::<_, ()>(())
        });
        assert_eq!(result, Ok(2));
        assert_eq!(read_char(), Some(b'c'));
        assert_eq!(read_char(), None);
    }

    #[test]
    fn failed_copyout_preserves_keyboard_prefix() {
        let mut buffer = KeyboardBuffer::new();
        assert!(buffer.push(b'x'));
        assert!(buffer.push(b'y'));
        let mut staging = [0u8; 2];

        // A failed copyout never reaches the consume step.
        let (count, generation) = buffer.peek_with_generation(&mut staging);
        assert_eq!(count, 2);
        assert_eq!(buffer.available(), 2);

        let (retry, retry_generation) = buffer.peek_with_generation(&mut staging);
        assert_eq!((retry, retry_generation), (count, generation));
        assert_eq!(&staging, b"xy");
        assert!(buffer.consume_if_generation(retry, retry_generation));
        assert!(buffer.is_empty());
    }

    #[test]
    fn concurrent_consumer_invalidates_peeked_prefix() {
        let mut buffer = KeyboardBuffer::new();
        for &ch in b"abc" {
            assert!(buffer.push(ch));
        }
        let mut first = [0u8; 2];
        let (count, generation) = buffer.peek_with_generation(&mut first);
        assert_eq!(&first, b"ab");

        // A producer append keeps the peeked prefix valid.
        assert!(buffer.push(b'd'));
        // Another reader takes 'a' before the first reader commits.
        assert_eq!(buffer.pop(), Some(b'a'));
        assert!(
            !buffer.consume_if_generation(count, generation),
            "stale prefix must not be consumed"
        );
        assert_eq!(buffer.available(), 3);

        let mut retry = [0u8; 2];
        let (count, generation) = buffer.peek_with_generation(&mut retry);
        assert_eq!(&retry, b"bc");
        assert!(buffer.consume_if_generation(count, generation));
        assert_eq!(buffer.pop(), Some(b'd'));

        let generation = buffer.peek_with_generation(&mut retry).1;
        buffer.clear();
        assert!(!buffer.consume_if_generation(0, generation));
    }

    #[test]
    fn ps2_mouse_resyncs_phase_after_lock_contention_drop() {
        // Hold MOUSE_RING while pushing a byte to simulate IRQ contention.
        let guard = MOUSE_RING.lock();
        assert!(push_ps2_mouse_byte(0x08).is_none());
        drop(guard);
        assert!(PS2_MOUSE_DESYNCED.load(Ordering::Acquire));

        // Next byte must reset phase to 0; a byte without bit 3 set is discarded,
        // then a clean 3-byte packet (0x09 = left button + sync bit, dx=5, dy=3) succeeds.
        assert!(push_ps2_mouse_byte(0x00).is_none());
        assert!(push_ps2_mouse_byte(0x09).is_none());
        assert!(push_ps2_mouse_byte(5).is_none());
        let pkt = push_ps2_mouse_byte(3).expect("complete resynced PS/2 packet");
        assert_eq!(pkt.buttons, 1);
        assert_eq!(pkt.dx, 5);
        assert_eq!(pkt.dy, -3);
    }
}
