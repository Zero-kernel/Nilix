//! Framebuffer Console Driver
//!
//! Provides pixel-based text rendering using GOP framebuffer.
//! This is the modern approach (like Linux fbcon) instead of legacy VGA text mode.

use core::fmt;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Mutex;

/// Physical memory offset for high-half mapping
const PHYS_OFFSET: u64 = 0xffff_ffff_8000_0000;

/// Default console palette indices (light gray on black).
const FG_INDEX: u8 = 7;
const BG_INDEX: u8 = 0;
const DEFAULT_STYLE: u8 = FG_INDEX | (BG_INDEX << 4);

/// Character cell dimensions (8x16 font)
const CHAR_WIDTH: usize = 8;
const CHAR_HEIGHT: usize = 16;

/// Bounded shadow text-cell grid covering up to 2048x2048 pixels (256x128 chars),
/// including 800x600, 1024x768, 1280x800, 1600x1200, and 1920x1080 GOP modes.
/// Eliminates MMIO VRAM readback during scrolling (`ptr::copy` on uncacheable
/// VRAM) while remaining completely static (zero heap allocation).
const MAX_CELL_ROWS: usize = 128;
const MAX_CELL_COLS: usize = 256;
const _: () = assert!(MAX_CELL_ROWS <= u128::BITS as usize);

/// Minimum TSC interval between full-screen scroll flushes (~16 ms / 60 Hz at
/// 2.4 GHz). Rapid scrolling coalesces in the RAM cell ring buffer instead of
/// copying megabytes of MMIO VRAM on every newline; `flush_if_due()` and
/// `flush_now()` ensure the final visible frame is always presented promptly.
const SCROLL_FLUSH_MIN_TSC: u64 = 40_000_000;

#[inline]
fn flush_interval_elapsed(now: u64, last: u64) -> bool {
    now.saturating_sub(last) >= SCROLL_FLUSH_MIN_TSC
}

#[inline]
fn encode_pixel(color: u32, format: PixelFormat) -> u32 {
    // The palette uses 0x00RRGGBB. GOP names the channels in memory order.
    let [_, r, g, b] = color.to_be_bytes();
    match format {
        PixelFormat::Rgb => u32::from_le_bytes([r, g, b, 0]),
        PixelFormat::Bgr => u32::from_le_bytes([b, g, r, 0]),
        PixelFormat::Unknown => color,
    }
}

#[inline]
fn read_tsc() -> u64 {
    #[cfg(target_os = "none")]
    {
        // SAFETY: RDTSC has no memory or privilege effect in Ring 0.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_os = "none"))]
    {
        0
    }
}

/// Pixel format
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum PixelFormat {
    Rgb = 0,
    Bgr = 1,
    Unknown = 2,
}

/// Framebuffer information passed from bootloader
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct FramebufferInfo {
    pub base: u64,
    pub size: usize,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub pixel_format: PixelFormat,
}

/// Snapshot of the active framebuffer geometry for `/dev/fb0` and DRM/KMS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FramebufferSnapshot {
    pub width: u32,
    pub height: u32,
    /// Bytes per scanline.
    pub stride_bytes: u32,
    pub bpp: u32,
    pub size: usize,
    pub phys_base: u64,
    pub pixel_format: PixelFormat,
}

/// Minimal zero-allocation ANSI/VT100 CSI parser state for `FramebufferWriter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnsiState {
    Normal,
    Esc,
    Csi,
}

/// Standard 16-color ANSI palette (0..7 normal, 8..15 bright) in 0x00RRGGBB.
const ANSI_PALETTE: [u32; 16] = [
    0x0000_0000, // 0: Black
    0x00AA_0000, // 1: Red
    0x0000_AA00, // 2: Green
    0x00AA_5500, // 3: Yellow/Brown
    0x0000_00AA, // 4: Blue
    0x00AA_00AA, // 5: Magenta
    0x0000_AAAA, // 6: Cyan
    0x00AA_AAAA, // 7: Light Gray
    0x0055_5555, // 8: Dark Gray
    0x00FF_5555, // 9: Bright Red
    0x0055_FF55, // 10: Bright Green
    0x00FF_FF55, // 11: Bright Yellow
    0x0055_55FF, // 12: Bright Blue
    0x00FF_55FF, // 13: Bright Magenta
    0x0055_FFFF, // 14: Bright Cyan
    0x00FF_FFFF, // 15: White
];

/// Upper bound of the bootloader's 1 GiB high-half direct map.
pub const EARLY_DIRECT_MAP_LIMIT: u64 = 0x4000_0000;

/// Upper bound of the bootloader's 4 GiB low identity map.
///
/// Framebuffers extending above this address are unmapped in the initial boot
/// page tables and must be deferred until `relocate()` installs a high-half
/// MMIO mapping (fixes `bootloader-1`).
pub const EARLY_IDENTITY_MAP_LIMIT: u64 = 0x1_0000_0000;

/// How the early console may access a validated GOP framebuffer before
/// `relocate_framebuffer()` creates a dedicated high-half MMIO mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyFramebufferAccess {
    /// Entire framebuffer lies within the 1 GiB high-half direct map.
    HighHalfDirectMap(u64),
    /// Entire framebuffer lies within the 4 GiB boot identity map.
    LowIdentityMap(u64),
    /// Framebuffer extends above 4 GiB: record geometry only, keep serial
    /// active, and start drawing only after `relocate()` maps it in high-half.
    DeferredUntilRelocate,
}

/// Decide whether a framebuffer at `[base, base + size)` is directly accessible
/// in the boot page tables or must be deferred until high-half MMIO relocation.
#[inline]
pub fn early_access_strategy(base: u64, size: usize) -> Option<EarlyFramebufferAccess> {
    if base == 0 || size == 0 {
        return None;
    }
    let fb_end = base.checked_add(size as u64)?;
    if fb_end <= EARLY_DIRECT_MAP_LIMIT {
        Some(EarlyFramebufferAccess::HighHalfDirectMap(
            base.checked_add(PHYS_OFFSET)?,
        ))
    } else if fb_end <= EARLY_IDENTITY_MAP_LIMIT {
        Some(EarlyFramebufferAccess::LowIdentityMap(base))
    } else {
        Some(EarlyFramebufferAccess::DeferredUntilRelocate)
    }
}

/// Framebuffer console writer
pub struct FramebufferWriter {
    /// Framebuffer base virtual address
    fb_base: u64,
    /// Width in pixels
    width: u32,
    /// Height in pixels
    height: u32,
    /// Bytes per scanline
    stride: u32,
    /// Pixel format
    pixel_format: PixelFormat,
    /// Current cursor column (in characters)
    col: usize,
    /// Current cursor row (in characters)
    row: usize,
    /// Maximum columns
    max_col: usize,
    /// Maximum rows
    max_row: usize,
    /// Two four-bit indices let deferred writes preserve the SGR color
    /// in effect at each cell, even across a later reset.
    fg_index: u8,
    bg_index: u8,
    /// Whether framebuffer is initialized
    initialized: bool,
    /// True when geometry was validated and recorded, but the physical range
    /// extends above 4 GiB so VRAM writes are deferred until `relocate()`.
    deferred: bool,
    /// True while `fb_base` points into the low boot identity map rather than
    /// the high-half direct map or a dedicated high-half MMIO relocation window.
    uses_low_identity: bool,
    /// Validated framebuffer size in bytes
    /// All pixel writes must stay within this bound
    fb_size: usize,
    /// Logical text-cell ring buffer (O(1) scroll without MMIO VRAM reads)
    cells: [[u8; MAX_CELL_COLS]; MAX_CELL_ROWS],
    /// Cells currently presented in VRAM (used to diff on coalesced scroll flush)
    presented: [[u8; MAX_CELL_COLS]; MAX_CELL_ROWS],
    styles: [[u8; MAX_CELL_COLS]; MAX_CELL_ROWS],
    presented_styles: [[u8; MAX_CELL_COLS]; MAX_CELL_ROWS],
    /// After a full erase, untouched rows are logically blank. Materialize
    /// them on first use or during the next rate-limited flush.
    clear_style: Option<u8>,
    blank_rows: u128,
    /// Ring-buffer index corresponding to logical screen row 0
    top_row: usize,
    /// True while a scroll or erase is awaiting the next VRAM sync
    redraw_pending: bool,
    /// TSC timestamp of the last full VRAM sync
    last_flush_tsc: u64,
    /// ANSI/VT100 CSI parser state
    ansi_state: AnsiState,
    /// Accumulated CSI numeric parameters (up to 8)
    ansi_params: [u16; 8],
    /// Number of CSI parameters parsed so far
    ansi_param_count: usize,
    /// Whether current parameter has received at least one digit
    ansi_has_digit: bool,
    /// True if CSI sequence started with `?` (DEC private mode)
    ansi_private: bool,
    /// Bold/bright SGR attribute
    ansi_bold: bool,
    /// Host-test counter incremented on every actual VRAM flush inside `flush_dirty_vram`.
    #[cfg(test)]
    flush_count: usize,
}

impl Default for FramebufferWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl FramebufferWriter {
    /// Create an uninitialized writer
    pub const fn new() -> Self {
        Self {
            fb_base: 0,
            width: 0,
            height: 0,
            stride: 0,
            pixel_format: PixelFormat::Bgr,
            col: 0,
            row: 0,
            max_col: 0,
            max_row: 0,
            fg_index: FG_INDEX,
            bg_index: BG_INDEX,
            styles: [[DEFAULT_STYLE; MAX_CELL_COLS]; MAX_CELL_ROWS],
            presented_styles: [[DEFAULT_STYLE; MAX_CELL_COLS]; MAX_CELL_ROWS],
            clear_style: None,
            blank_rows: 0,
            initialized: false,
            deferred: false,
            uses_low_identity: false,
            fb_size: 0,
            cells: [[b' '; MAX_CELL_COLS]; MAX_CELL_ROWS],
            presented: [[b' '; MAX_CELL_COLS]; MAX_CELL_ROWS],
            top_row: 0,
            redraw_pending: false,
            last_flush_tsc: 0,
            ansi_state: AnsiState::Normal,
            ansi_params: [0; 8],
            ansi_param_count: 0,
            ansi_has_digit: false,
            ansi_private: false,
            ansi_bold: false,
            #[cfg(test)]
            flush_count: 0,
        }
    }

    /// Initialize with framebuffer info
    pub fn init(&mut self, info: &FramebufferInfo) {
        self.initialized = false;
        self.deferred = false;
        self.uses_low_identity = false;

        // Validate framebuffer base and dimensions with checked arithmetic to
        // prevent null/overflowing stride or size calculations.
        if info.base == 0 || info.size == 0 || info.width == 0 || info.height == 0 {
            return;
        }
        let Some(stride_u32) = info.stride.checked_mul(4) else {
            return;
        };
        let stride_bytes = stride_u32 as usize;
        let Some(required_size) = stride_bytes.checked_mul(info.height as usize) else {
            return;
        };
        if required_size == 0 || required_size > info.size {
            // Invalid framebuffer info - dimensions exceed buffer size
            // Refuse to initialize to prevent out-of-bounds writes
            return;
        }

        // Also validate that width fits within stride
        if info.width > info.stride {
            return;
        }

        let Some(strategy) = early_access_strategy(info.base, info.size) else {
            return;
        };

        self.width = info.width;
        self.height = info.height;
        // IMPORTANT: UEFI GOP stride is in PIXELS, convert to BYTES (4 bytes per pixel)
        self.stride = stride_u32;
        self.pixel_format = info.pixel_format;
        self.max_col = ((info.width as usize) / CHAR_WIDTH).min(MAX_CELL_COLS);
        self.max_row = ((info.height as usize) / CHAR_HEIGHT).min(MAX_CELL_ROWS);
        self.col = 0;
        self.row = 0;
        self.top_row = 0;
        self.redraw_pending = false;
        self.last_flush_tsc = read_tsc();
        // Store validated framebuffer size for bounds checking
        self.fb_size = info.size;

        // Store framebuffer physical info for relocation and security hardening.
        unsafe {
            FRAMEBUFFER_PHYS_BASE = info.base;
            FRAMEBUFFER_SIZE = info.size;
            FRAMEBUFFER_DRAWN_SIZE = required_size;
        }

        match strategy {
            EarlyFramebufferAccess::HighHalfDirectMap(va) => {
                self.fb_base = va;
                self.initialized = true;
                self.deferred = false;
                self.uses_low_identity = false;
                // Clear screen with background color
                self.clear_screen();
            }
            EarlyFramebufferAccess::LowIdentityMap(va) => {
                self.fb_base = va;
                self.initialized = true;
                self.deferred = false;
                self.uses_low_identity = true;
                // Clear screen with background color
                self.clear_screen();
            }
            EarlyFramebufferAccess::DeferredUntilRelocate => {
                // bootloader-1: physical range extends past the 4 GiB boot
                // identity map. Keep serial console active and defer all VRAM
                // writes until `relocate()` installs a high-half MMIO mapping.
                self.fb_base = 0;
                self.initialized = false;
                self.deferred = true;
                self.uses_low_identity = false;
            }
        }
    }

    /// Check if writer is initialized
    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Check if writer geometry is recorded and waiting for high-half MMIO relocation
    #[inline]
    pub fn is_deferred(&self) -> bool {
        self.deferred
    }

    /// True when the framebuffer console is either deferred (above 4 GiB) or
    /// currently drawing through the low boot identity map, and therefore MUST
    /// be relocated to a dedicated high-half MMIO mapping before switching to
    /// user address spaces. Returns `false` once already on the high-half direct
    /// map or after `activate_relocated()` succeeds.
    #[inline]
    pub fn needs_relocation(&self) -> bool {
        self.deferred || (self.initialized && self.uses_low_identity)
    }

    /// Switch an active framebuffer to its high-half MMIO mapping, or activate
    /// a deferred above-4-GiB framebuffer once its high-half mapping exists.
    pub fn activate_relocated(&mut self, virt: u64, mapped_len: usize) -> bool {
        if virt == 0 || mapped_len == 0 {
            return false;
        }
        // Note: `self.stride` is already stored in BYTES (`info.stride * 4`).
        let Some(required) = (self.stride as usize).checked_mul(self.height as usize) else {
            return false;
        };
        if required == 0 || required > mapped_len {
            return false;
        }
        if self.initialized {
            self.fb_base = virt;
            self.fb_size = self.fb_size.min(mapped_len);
            self.uses_low_identity = false;
            true
        } else if self.deferred {
            self.fb_base = virt;
            self.fb_size = self.fb_size.min(mapped_len);
            self.deferred = false;
            self.uses_low_identity = false;
            self.initialized = true;
            self.clear_screen();
            true
        } else {
            false
        }
    }

    #[inline]
    fn logical_to_ring_row(&self, logical_row: usize) -> usize {
        if self.max_row == 0 {
            0
        } else {
            (self.top_row + logical_row) % self.max_row
        }
    }

    /// Draw a single character directly to VRAM using write-only 32-bit stores
    /// (zero MMIO reads, single up-front bounds check per glyph).
    fn draw_char(&self, c: char, char_col: usize, char_row: usize, style: u8) {
        if !self.initialized || char_col >= self.max_col || char_row >= self.max_row {
            return;
        }
        let stride = self.stride as usize;
        let base_offset = (char_row * CHAR_HEIGHT)
            .saturating_mul(stride)
            .saturating_add(char_col * CHAR_WIDTH * 4);
        let last_row_end = base_offset
            .saturating_add((CHAR_HEIGHT - 1).saturating_mul(stride))
            .saturating_add(CHAR_WIDTH * 4);
        // Verify entire 8x16 glyph stays within validated framebuffer bounds.
        if last_row_end > self.fb_size {
            return;
        }

        let fg = encode_pixel(ANSI_PALETTE[(style & 15) as usize], self.pixel_format);
        let bg = encode_pixel(ANSI_PALETTE[(style >> 4) as usize], self.pixel_format);
        let mut row_addr = self.fb_base + base_offset as u64;
        let aligned_u64 = (row_addr & 7) == 0 && (stride & 7) == 0;

        if c == ' ' {
            if aligned_u64 {
                let bg2 = ((bg as u64) << 32) | (bg as u64);
                for _ in 0..CHAR_HEIGHT {
                    let row_ptr = row_addr as *mut u64;
                    unsafe {
                        ptr::write_volatile(row_ptr, bg2);
                        ptr::write_volatile(row_ptr.add(1), bg2);
                        ptr::write_volatile(row_ptr.add(2), bg2);
                        ptr::write_volatile(row_ptr.add(3), bg2);
                    }
                    row_addr += stride as u64;
                }
            } else {
                for _ in 0..CHAR_HEIGHT {
                    let row_ptr = row_addr as *mut u32;
                    unsafe {
                        for col in 0..CHAR_WIDTH {
                            ptr::write_volatile(row_ptr.add(col), bg);
                        }
                    }
                    row_addr += stride as u64;
                }
            }
            return;
        }

        let bitmap = get_font_bitmap(c);
        if aligned_u64 {
            let fg64 = fg as u64;
            let bg64 = bg as u64;
            for &bits in bitmap.iter() {
                let row_ptr = row_addr as *mut u64;
                let p0 = if (bits & 0x80) != 0 { fg64 } else { bg64 };
                let p1 = if (bits & 0x40) != 0 { fg64 } else { bg64 };
                let p2 = if (bits & 0x20) != 0 { fg64 } else { bg64 };
                let p3 = if (bits & 0x10) != 0 { fg64 } else { bg64 };
                let p4 = if (bits & 0x08) != 0 { fg64 } else { bg64 };
                let p5 = if (bits & 0x04) != 0 { fg64 } else { bg64 };
                let p6 = if (bits & 0x02) != 0 { fg64 } else { bg64 };
                let p7 = if (bits & 0x01) != 0 { fg64 } else { bg64 };
                unsafe {
                    ptr::write_volatile(row_ptr, p0 | (p1 << 32));
                    ptr::write_volatile(row_ptr.add(1), p2 | (p3 << 32));
                    ptr::write_volatile(row_ptr.add(2), p4 | (p5 << 32));
                    ptr::write_volatile(row_ptr.add(3), p6 | (p7 << 32));
                }
                row_addr += stride as u64;
            }
        } else {
            for &bits in bitmap.iter() {
                let row_ptr = row_addr as *mut u32;
                unsafe {
                    for col in 0..CHAR_WIDTH {
                        let pixel = if (bits >> (7 - col)) & 1 != 0 { fg } else { bg };
                        ptr::write_volatile(row_ptr.add(col), pixel);
                    }
                }
                row_addr += stride as u64;
            }
        }
    }

    #[inline]
    fn style(&self) -> u8 {
        self.fg_index | (self.bg_index << 4)
    }

    /// Boot, graphics handoff and explicit clears are synchronous.
    pub fn clear_screen(&mut self) {
        self.defer_clear();
        self.flush_dirty_vram(read_tsc());
    }

    /// ANSI erase/reset performs constant work independent of resolution.
    fn defer_clear(&mut self) {
        if !self.initialized {
            return;
        }
        self.clear_style = Some(self.style());
        self.blank_rows = u128::MAX;
        self.col = 0;
        self.row = 0;
        self.top_row = 0;
        self.redraw_pending = true;
        FB_DIRTY.store(true, Ordering::Release);
    }

    fn blank_row(&mut self, row: usize, style: u8) {
        self.cells[row][..self.max_col].fill(b' ');
        self.styles[row][..self.max_col].fill(style);
        self.blank_rows &= !(1u128 << row);
    }

    fn fill_background(&self, style: u8) {
        // Fast fill: write entire framebuffer
        let total_bytes = self.height as usize * self.stride as usize;

        // Clamp to validated framebuffer size
        let safe_bytes = total_bytes.min(self.fb_size);
        let pixel_value = encode_pixel(ANSI_PALETTE[(style >> 4) as usize], self.pixel_format);

        // Fill 4 bytes at a time
        let ptr = self.fb_base as *mut u32;
        let count = safe_bytes / 4;
        for i in 0..count {
            unsafe {
                ptr::write_volatile(ptr.add(i), pixel_value);
            }
        }
    }

    /// Scroll screen up by one line in O(max_col) RAM without any MMIO VRAM reads.
    /// The actual VRAM redraw is coalesced via `flush_dirty_vram()`.
    fn scroll_up(&mut self) {
        if !self.initialized || self.max_row == 0 || self.max_col == 0 {
            return;
        }
        if self.max_row > 1 {
            self.top_row = (self.top_row + 1) % self.max_row;
        }
        let bottom_ring_row = self.logical_to_ring_row(self.max_row - 1);
        self.blank_row(bottom_ring_row, self.style());
        self.redraw_pending = true;
        FB_DIRTY.store(true, Ordering::Release);
    }

    /// Synchronize any pending scrolled shadow cells to VRAM using diffed
    /// write-only glyph blits (zero MMIO reads, skipping unchanged cells).
    fn flush_dirty_vram(&mut self, now_tsc: u64) {
        if !self.initialized || !self.redraw_pending {
            return;
        }
        #[cfg(test)]
        {
            self.flush_count += 1;
        }
        let clear = self.clear_style.take();
        if let Some(style) = clear {
            self.fill_background(style);
        }
        for logical_row in 0..self.max_row {
            let ring_row = self.logical_to_ring_row(logical_row);
            if let Some(style) = clear {
                if self.blank_rows & (1u128 << ring_row) != 0 {
                    self.blank_row(ring_row, style);
                }
                self.presented[logical_row][..self.max_col].fill(b' ');
                self.presented_styles[logical_row][..self.max_col].fill(style);
            }
            for col in 0..self.max_col {
                self.present_cell(ring_row, col, logical_row);
            }
        }
        self.blank_rows = 0;
        self.redraw_pending = false;
        // Leave an entire interval after even a slow MMIO repaint.
        #[cfg(target_os = "none")]
        let now_tsc = read_tsc().max(now_tsc);
        self.last_flush_tsc = now_tsc;
        LAST_FLUSH_TSC.store(now_tsc, Ordering::Relaxed);
        FB_DIRTY.store(false, Ordering::Release);
    }

    #[inline]
    fn present_cell(&mut self, ring_row: usize, col: usize, row: usize) {
        let ch = self.cells[ring_row][col];
        let style = self.styles[ring_row][col];
        if self.presented[row][col] != ch || self.presented_styles[row][col] != style {
            self.draw_char(ch as char, col, row, style);
            self.presented[row][col] = ch;
            self.presented_styles[row][col] = style;
        }
    }

    #[inline]
    fn write_cell(&mut self, ch: u8, col: usize, row: usize) {
        if col >= self.max_col || row >= self.max_row {
            return;
        }
        let ring_row = self.logical_to_ring_row(row);
        if self.blank_rows & (1u128 << ring_row) != 0 {
            if let Some(style) = self.clear_style {
                self.blank_row(ring_row, style);
            }
        }
        self.cells[ring_row][col] = ch;
        self.styles[ring_row][col] = self.style();
        if !self.redraw_pending {
            self.present_cell(ring_row, col, row);
        }
    }

    #[inline]
    fn scroll_flush_due(&self, now_tsc: u64) -> bool {
        #[cfg(target_os = "none")]
        {
            flush_interval_elapsed(now_tsc, self.last_flush_tsc)
        }
        #[cfg(not(target_os = "none"))]
        {
            let _ = now_tsc;
            true
        }
    }

    fn reset_ansi_parser(&mut self) {
        self.ansi_state = AnsiState::Normal;
        self.ansi_params = [0; 8];
        self.ansi_param_count = 0;
        self.ansi_has_digit = false;
        self.ansi_private = false;
    }

    fn apply_ansi_sgr(&mut self) {
        let count = if self.ansi_param_count == 0 {
            1
        } else {
            self.ansi_param_count
        };
        for i in 0..count {
            let code = self.ansi_params[i];
            match code {
                0 => {
                    self.fg_index = FG_INDEX;
                    self.bg_index = BG_INDEX;
                    self.ansi_bold = false;
                }
                1 => {
                    self.ansi_bold = true;
                }
                22 => {
                    self.ansi_bold = false;
                }
                30..=37 => {
                    let idx = (code - 30) as usize + if self.ansi_bold { 8 } else { 0 };
                    self.fg_index = idx as u8;
                }
                39 => self.fg_index = FG_INDEX,
                40..=47 => {
                    self.bg_index = (code - 40) as u8;
                }
                49 => self.bg_index = BG_INDEX,
                90..=97 => {
                    self.fg_index = (code - 90 + 8) as u8;
                }
                100..=107 => {
                    self.bg_index = (code - 100 + 8) as u8;
                }
                _ => {}
            }
        }
    }

    fn execute_ansi_csi(&mut self, final_byte: u8) {
        if self.ansi_has_digit && self.ansi_param_count < self.ansi_params.len() {
            self.ansi_param_count += 1;
        }
        if self.ansi_private {
            // Silently ignore DEC private modes (?25h/?25l cursor visibility, ?1049h alt screen)
            self.reset_ansi_parser();
            return;
        }
        let p0 = self.ansi_params[0] as usize;
        let p1 = self.ansi_params[1] as usize;
        match final_byte {
            b'm' => self.apply_ansi_sgr(),
            b'H' | b'f' => {
                let target_row = p0.saturating_sub(1).min(self.max_row.saturating_sub(1));
                let target_col = p1.saturating_sub(1).min(self.max_col.saturating_sub(1));
                self.row = target_row;
                self.col = target_col;
            }
            b'A' => {
                let n = p0.max(1);
                self.row = self.row.saturating_sub(n);
            }
            b'B' => {
                let n = p0.max(1);
                self.row = (self.row + n).min(self.max_row.saturating_sub(1));
            }
            b'C' => {
                let n = p0.max(1);
                self.col = (self.col + n).min(self.max_col.saturating_sub(1));
            }
            b'D' => {
                let n = p0.max(1);
                self.col = self.col.saturating_sub(n);
            }
            b'J' => {
                if p0 == 2 || p0 == 3 || (p0 == 0 && self.col == 0 && self.row == 0) {
                    self.defer_clear();
                } else if p0 == 0 {
                    // A suffix can also span almost the whole viewport.
                    self.redraw_pending = true;
                    FB_DIRTY.store(true, Ordering::Release);
                    for c in self.col..self.max_col {
                        self.write_cell(b' ', c, self.row);
                    }
                    for r in (self.row + 1)..self.max_row {
                        for c in 0..self.max_col {
                            self.write_cell(b' ', c, r);
                        }
                    }
                }
            }
            b'K' => match p0 {
                0 => {
                    for c in self.col..self.max_col {
                        self.write_cell(b' ', c, self.row);
                    }
                }
                1 => {
                    for c in 0..=self.col.min(self.max_col.saturating_sub(1)) {
                        self.write_cell(b' ', c, self.row);
                    }
                }
                2 => {
                    for c in 0..self.max_col {
                        self.write_cell(b' ', c, self.row);
                    }
                }
                _ => {}
            },
            _ => {}
        }
        self.reset_ansi_parser();
    }

    /// Write a single byte (with ANSI/VT100 CSI escape sequence support)
    pub fn write_byte(&mut self, byte: u8) {
        if !self.initialized || self.max_row == 0 || self.max_col == 0 {
            return;
        }

        match self.ansi_state {
            AnsiState::Esc => {
                if byte == b'[' {
                    self.ansi_state = AnsiState::Csi;
                    self.ansi_params = [0; 8];
                    self.ansi_param_count = 0;
                    self.ansi_has_digit = false;
                    self.ansi_private = false;
                    return;
                }
                self.reset_ansi_parser();
                // Non-CSI escape sequences (e.g. ESC c reset) are consumed cleanly.
                if byte == b'c' {
                    self.fg_index = FG_INDEX;
                    self.bg_index = BG_INDEX;
                    self.ansi_bold = false;
                    self.defer_clear();
                }
                return;
            }
            AnsiState::Csi => {
                match byte {
                    b'?' if !self.ansi_has_digit && self.ansi_param_count == 0 => {
                        self.ansi_private = true;
                    }
                    b'0'..=b'9' => {
                        let idx = self.ansi_param_count.min(self.ansi_params.len() - 1);
                        self.ansi_params[idx] = self.ansi_params[idx]
                            .saturating_mul(10)
                            .saturating_add((byte - b'0') as u16);
                        self.ansi_has_digit = true;
                    }
                    b';' => {
                        if self.ansi_param_count + 1 < self.ansi_params.len() {
                            self.ansi_param_count += 1;
                        }
                        self.ansi_has_digit = false;
                    }
                    0x40..=0x7E => {
                        self.execute_ansi_csi(byte);
                    }
                    _ => {
                        self.reset_ansi_parser();
                    }
                }
                return;
            }
            AnsiState::Normal => {
                if byte == 0x1B {
                    self.ansi_state = AnsiState::Esc;
                    return;
                }
            }
        }

        match byte {
            b'\n' => {
                self.col = 0;
                self.row += 1;
                if self.row >= self.max_row {
                    self.scroll_up();
                    self.row = self.max_row - 1;
                }
            }
            b'\r' => {
                self.col = 0;
            }
            b'\t' => {
                // Tab: advance to next 8-character boundary
                let next = (self.col + 8) & !7;
                for _ in self.col..next.min(self.max_col) {
                    self.write_cell(b' ', self.col, self.row);
                    self.col += 1;
                }
                if self.col >= self.max_col {
                    self.col = 0;
                    self.row += 1;
                    if self.row >= self.max_row {
                        self.scroll_up();
                        self.row = self.max_row - 1;
                    }
                }
            }
            0x08 => {
                // Backspace
                if self.col > 0 {
                    self.col -= 1;
                    self.write_cell(b' ', self.col, self.row);
                }
            }
            byte => {
                // Printable character
                if self.col >= self.max_col {
                    self.col = 0;
                    self.row += 1;
                    if self.row >= self.max_row {
                        self.scroll_up();
                        self.row = self.max_row - 1;
                    }
                }
                let c = if (0x20..0x7f).contains(&byte) {
                    byte
                } else {
                    b'?' // Replace unprintable with '?'
                };
                self.write_cell(c, self.col, self.row);
                self.col += 1;
            }
        }
    }

    /// Write a string
    pub fn write_string(&mut self, s: &str) {
        for byte in s.bytes() {
            self.write_byte(byte);
        }
    }

    /// Render formatted text and flush deferred scroll/erase redraws only once
    /// the rate-limit interval (`SCROLL_FLUSH_MIN_TSC`) has elapsed.
    fn write_fmt_rate_limited(
        &mut self,
        args: fmt::Arguments,
        mut sample_tsc: impl FnMut() -> u64,
    ) {
        use core::fmt::Write;
        // A formatting error must not panic while the display is held.
        let _ = self.write_fmt(args);
        if self.redraw_pending {
            let now_tsc = sample_tsc();
            if flush_interval_elapsed(now_tsc, self.last_flush_tsc) {
                self.flush_dirty_vram(now_tsc);
            }
        }
    }
}

impl fmt::Write for FramebufferWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.write_string(s);
        Ok(())
    }
}

/// Global framebuffer writer.
///
/// Lock it only inside `vga_buffer::with_display`, which detects
/// same-CPU re-entry (it keeps the caller's IRQ state).
pub static WRITER: Mutex<FramebufferWriter> = Mutex::new(FramebufferWriter::new());

/// lock-free mirror of `WRITER.initialized`, so every print no
/// longer takes the writer lock just to choose a backend.
static FB_INITIALIZED: AtomicBool = AtomicBool::new(false);
/// Lock-free mirror of `WRITER.deferred` (above-4-GiB framebuffer waiting for
/// high-half MMIO relocation).
static FB_DEFERRED: AtomicBool = AtomicBool::new(false);
/// Lock-free mirror of `WRITER.redraw_pending` for cheap 60 Hz tail flushes.
static FB_DIRTY: AtomicBool = AtomicBool::new(false);
/// Lock-free mirror of `WRITER.last_flush_tsc`.
static LAST_FLUSH_TSC: AtomicU64 = AtomicU64::new(0);

/// Framebuffer physical base address (for security module to query)
static mut FRAMEBUFFER_PHYS_BASE: u64 = 0;
/// Framebuffer size in bytes
static mut FRAMEBUFFER_SIZE: usize = 0;
/// Bytes the console draws (stride x height), at most `FRAMEBUFFER_SIZE`.
static mut FRAMEBUFFER_DRAWN_SIZE: usize = 0;

/// Get the framebuffer physical memory region
///
/// Returns (base_phys_addr, size) if framebuffer is initialized, None otherwise.
/// Used by security module to preserve this region as writable during identity
/// map hardening.
pub fn get_framebuffer_region() -> Option<(u64, usize)> {
    unsafe {
        if FRAMEBUFFER_PHYS_BASE != 0 && FRAMEBUFFER_SIZE != 0 {
            Some((FRAMEBUFFER_PHYS_BASE, FRAMEBUFFER_SIZE))
        } else {
            None
        }
    }
}

/// Approach A: draw through `virt`, a high-half mapping
/// of the first `mapped_len` bytes of the framebuffer (at least the drawn
/// region). Its identity address exists only in the boot page table; user
/// address spaces carry no identity map. Also activates a deferred above-4-GiB
/// framebuffer once its high-half MMIO mapping is installed.
pub fn relocate(virt: u64, mapped_len: usize) {
    let state = crate::vga_buffer::with_display(|| {
        let mut writer = WRITER.lock();
        let _ = writer.activate_relocated(virt, mapped_len);
        (writer.is_initialized(), writer.is_deferred())
    });
    if let Some((initialized, deferred)) = state {
        FB_INITIALIZED.store(initialized, Ordering::Release);
        FB_DEFERRED.store(deferred, Ordering::Release);
    }
}

/// The drawn part of the framebuffer, `(physical base, stride x height bytes)`:
/// what a relocated console must map. `None` without a framebuffer console.
pub fn get_drawn_region() -> Option<(u64, usize)> {
    unsafe {
        if FRAMEBUFFER_PHYS_BASE != 0 && FRAMEBUFFER_DRAWN_SIZE != 0 {
            Some((FRAMEBUFFER_PHYS_BASE, FRAMEBUFFER_DRAWN_SIZE))
        } else {
            None
        }
    }
}

/// Turn the framebuffer console off: no high-half mapping of it could be
/// made. Output stays on the serial port only, because the text buffer is not
/// the display of a boot whose firmware handed over a framebuffer.
pub fn disable() {
    crate::vga_buffer::with_display(|| {
        let mut writer = WRITER.lock();
        writer.initialized = false;
        writer.deferred = false;
        writer.uses_low_identity = false;
        writer.redraw_pending = false;
        FB_INITIALIZED.store(false, Ordering::Release);
        FB_DEFERRED.store(false, Ordering::Release);
        FB_DIRTY.store(false, Ordering::Release);
    });
}

/// Initialize framebuffer console with info from bootloader
pub fn init(info: &FramebufferInfo) {
    let state = crate::vga_buffer::with_display(|| {
        let mut writer = WRITER.lock();
        writer.init(info);
        (writer.is_initialized(), writer.is_deferred())
    });
    let (initialized, deferred) = state.unwrap_or((false, false));
    FB_INITIALIZED.store(initialized, Ordering::Release);
    FB_DEFERRED.store(deferred, Ordering::Release);
}

/// Check if framebuffer is initialized
pub fn is_initialized() -> bool {
    FB_INITIALIZED.load(Ordering::Acquire)
}

/// Check if framebuffer initialization is deferred until high-half MMIO relocation
pub fn is_deferred() -> bool {
    FB_DEFERRED.load(Ordering::Acquire)
}

/// True when the framebuffer console needs high-half MMIO relocation (either
/// deferred above 4 GiB or currently drawing through the low identity map).
pub fn needs_relocation() -> bool {
    crate::vga_buffer::with_display(|| WRITER.lock().needs_relocation()).unwrap_or(true)
}

/// Whether the console VT is in `KD_GRAPHICS` mode (silences fbcon text drawing
/// while preserving serial output and `/dev/fb0` direct pixel writes).
static GRAPHICS_MODE: AtomicBool = AtomicBool::new(false);
/// Whether a DRM/KMS compositor currently owns the active GOP scanout.
/// Silences kernel fbcon text overwrites on top of DRM frames without altering
/// `/dev/tty1`'s `KDGETMODE` state.
static DRM_SCANOUT_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Query whether the framebuffer console is currently in `KD_GRAPHICS` mode.
#[inline]
pub fn is_graphics_mode() -> bool {
    GRAPHICS_MODE.load(Ordering::Acquire)
}

/// Notify fbcon that DRM/KMS scanout is actively presenting frames on GOP.
pub fn set_drm_scanout_active(active: bool) {
    let prev = DRM_SCANOUT_ACTIVE.swap(active, Ordering::AcqRel);
    if prev != active {
        invalidate_drm_blit_cache();
    }
}

const DRM_BLIT_MAX_ROWS: usize = 2160;
const DRM_BLIT_MAX_ROW_BYTES: usize = 16384;

struct DrmBlitRowCache {
    target: Option<FbAperture>,
    width_bytes: usize,
    height_rows: usize,
    h1: [u64; DRM_BLIT_MAX_ROWS],
    h2: [u64; DRM_BLIT_MAX_ROWS],
    row_buf: [u8; DRM_BLIT_MAX_ROW_BYTES],
}

static DRM_BLIT_ROW_CACHE: Mutex<DrmBlitRowCache> = Mutex::new(DrmBlitRowCache {
    target: None,
    width_bytes: 0,
    height_rows: 0,
    h1: [0; DRM_BLIT_MAX_ROWS],
    h2: [0; DRM_BLIT_MAX_ROWS],
    row_buf: [0; DRM_BLIT_MAX_ROW_BYTES],
});

/// Process-context lock serializing `/dev/fb0` and DRM scanout VRAM accesses
/// and `DRM_BLIT_ROW_CACHE` invalidation. Never taken by IRQ or console `_print`
/// paths, so locking it cannot self-deadlock on same-CPU interrupts.
static FB_VRAM_LOCK: Mutex<()> = Mutex::new(());

#[inline]
fn invalidate_drm_blit_cache() {
    DRM_BLIT_ROW_CACHE.lock().target = None;
}

/// Write `src` bytes into MMIO VRAM at `dst` using 64-bit aligned volatile
/// stores (avoiding raw `&mut [u8]` references over MMIO).
///
/// # Safety
/// Caller must guarantee `dst..dst + src.len()` lies within the validated GOP
/// framebuffer aperture and is serialized via `FB_VRAM_LOCK`.
#[inline]
unsafe fn write_vram_volatile(dst: *mut u8, src: &[u8]) {
    let n = src.len();
    let mut i = 0usize;
    while i < n && ((dst as usize + i) & 7) != 0 {
        ptr::write_volatile(dst.add(i), src[i]);
        i += 1;
    }
    while i + 8 <= n {
        let word = u64::from_ne_bytes([
            src[i],
            src[i + 1],
            src[i + 2],
            src[i + 3],
            src[i + 4],
            src[i + 5],
            src[i + 6],
            src[i + 7],
        ]);
        ptr::write_volatile(dst.add(i) as *mut u64, word);
        i += 8;
    }
    while i < n {
        ptr::write_volatile(dst.add(i), src[i]);
        i += 1;
    }
}

#[inline]
fn hash_row_128(row: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let chunks = row.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let w = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h1 = (h1 ^ w).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2.rotate_left(13).wrapping_add(w ^ 0x9e37_79b9_7f4a_7c15);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h1 = (h1 ^ tail).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2
            .rotate_left(13)
            .wrapping_add(tail ^ 0x9e37_79b9_7f4a_7c15);
    }
    (h1, h2)
}

/// Switch framebuffer console between `KD_TEXT` (`false`) and `KD_GRAPHICS` (`true`).
pub fn set_graphics_mode(enabled: bool) {
    let prev = GRAPHICS_MODE.swap(enabled, Ordering::AcqRel);
    if prev && !enabled && is_initialized() {
        let _ = crate::vga_buffer::with_display(|| {
            let mut writer = WRITER.lock();
            writer.clear_screen();
        });
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FbAperture {
    fb_base: u64,
    fb_size: usize,
    width: u32,
    height: u32,
    stride: u32,
    pixel_format: PixelFormat,
    phys_base: u64,
}

/// Snapshot validated framebuffer aperture metadata via `vga_buffer::with_display`
/// so `/dev/fb0` and DRM blit paths never acquire `WRITER` directly with IRQs
/// enabled (preventing same-CPU IRQ self-deadlock) and never hold `WRITER`
/// across slow MMIO VRAM reads/writes.
fn fb_aperture_snapshot() -> Option<FbAperture> {
    if !is_initialized() {
        return None;
    }
    crate::vga_buffer::with_display(|| {
        let writer = WRITER.lock();
        if !writer.initialized || writer.fb_base == 0 || writer.fb_size == 0 {
            return None;
        }
        // SAFETY: `FRAMEBUFFER_PHYS_BASE` is initialized once at boot before
        // `FB_INITIALIZED` is published with Release ordering.
        let phys_base = unsafe { FRAMEBUFFER_PHYS_BASE };
        Some(FbAperture {
            fb_base: writer.fb_base,
            fb_size: writer.fb_size,
            width: writer.width,
            height: writer.height,
            stride: writer.stride,
            pixel_format: writer.pixel_format,
            phys_base,
        })
    })
    .flatten()
}

/// Snapshot of active framebuffer geometry for `/dev/fb0` and DRM/KMS.
pub fn fb_info_snapshot() -> Option<FramebufferSnapshot> {
    let ap = fb_aperture_snapshot()?;
    Some(FramebufferSnapshot {
        width: ap.width,
        height: ap.height,
        stride_bytes: ap.stride,
        bpp: 32,
        size: ap.fb_size,
        phys_base: ap.phys_base,
        pixel_format: ap.pixel_format,
    })
}

/// Read raw bytes from the active GOP framebuffer starting at `offset` (used by `/dev/fb0`).
pub fn read_fb_bytes(offset: usize, buf: &mut [u8]) -> usize {
    if buf.is_empty() {
        return 0;
    }
    let Some(ap) = fb_aperture_snapshot() else {
        return 0;
    };
    if offset >= ap.fb_size {
        return 0;
    }
    let _vram_guard = FB_VRAM_LOCK.lock();
    let n = buf.len().min(ap.fb_size - offset);
    let base = ap.fb_base as *const u8;
    let mut i = 0usize;
    // Align to 8 bytes before issuing 64-bit volatile MMIO loads.
    while i < n && ((base as usize + offset + i) & 7) != 0 {
        // SAFETY: `offset + i < ap.fb_size` is bounds-checked against validated GOP aperture.
        buf[i] = unsafe { ptr::read_volatile(base.add(offset + i)) };
        i += 1;
    }
    while i + 8 <= n {
        // SAFETY: `base.add(offset + i)` is 8-byte aligned and `offset + i + 8 <= ap.fb_size`.
        let word = unsafe { ptr::read_volatile(base.add(offset + i) as *const u64) };
        buf[i..i + 8].copy_from_slice(&word.to_ne_bytes());
        i += 8;
    }
    while i < n {
        // SAFETY: `offset + i < ap.fb_size` is bounds-checked against validated GOP aperture.
        buf[i] = unsafe { ptr::read_volatile(base.add(offset + i)) };
        i += 1;
    }
    n
}

/// Write raw bytes directly into the active GOP framebuffer starting at `offset` (used by `/dev/fb0`).
pub fn write_fb_bytes(offset: usize, data: &[u8]) -> usize {
    if data.is_empty() {
        return 0;
    }
    let Some(ap) = fb_aperture_snapshot() else {
        return 0;
    };
    if offset >= ap.fb_size {
        return 0;
    }
    let _vram_guard = FB_VRAM_LOCK.lock();
    invalidate_drm_blit_cache();
    let n = data.len().min(ap.fb_size - offset);
    let base = ap.fb_base as *mut u8;
    // SAFETY: `offset + n <= ap.fb_size` and `FB_VRAM_LOCK` serializes VRAM access.
    unsafe { write_vram_volatile(base.add(offset), &data[..n]) };
    n
}

/// Clear the linear framebuffer to solid black (used when disabling DRM CRTC scanout).
pub fn clear_black() {
    if !is_initialized() {
        return;
    }
    let _vram_guard = FB_VRAM_LOCK.lock();
    invalidate_drm_blit_cache();
    let _ = crate::vga_buffer::with_display(|| {
        let mut writer = WRITER.lock();
        if writer.initialized && writer.fb_base != 0 && writer.stride != 0 {
            writer.clear_screen();
        }
    });
}

/// Blit a 32-bit BGRA/XRGB dumb-buffer scanout onto the active GOP framebuffer.
pub fn blit_bgra32(width: u32, height: u32, src_pitch: u32, src: &[u8]) -> bool {
    if width == 0 || height == 0 || src_pitch == 0 {
        return false;
    }
    let Some(ap) = fb_aperture_snapshot() else {
        return false;
    };
    if ap.stride == 0 {
        return false;
    }
    let _vram_guard = FB_VRAM_LOCK.lock();
    invalidate_drm_blit_cache();
    if ap.pixel_format == PixelFormat::Rgb {
        // Share the reader's staging buffers for conversion. BGR can write directly.
        // SAFETY: The snapshot names the validated GOP aperture and we hold FB_VRAM_LOCK.
        return unsafe {
            blit_bgra32_rows(ap, width, height, src_pitch, 0, src.len(), |off, dst| {
                dst.copy_from_slice(&src[off..off + dst.len()]);
                dst.len()
            })
        };
    }
    let copy_w = (width.min(ap.width) as usize).saturating_mul(4);
    let copy_h = height.min(ap.height) as usize;
    let src_stride = src_pitch as usize;
    let dst_stride = ap.stride as usize;
    let base = ap.fb_base as *mut u8;
    for y in 0..copy_h {
        let src_off = y.saturating_mul(src_stride);
        let dst_off = y.saturating_mul(dst_stride);
        let Some(src_end) = src_off.checked_add(copy_w) else {
            break;
        };
        let Some(dst_end) = dst_off.checked_add(copy_w) else {
            break;
        };
        if src_end > src.len() || dst_end > ap.fb_size {
            break;
        }
        // SAFETY: `src_off + copy_w <= src.len()`, `dst_off + copy_w <= ap.fb_size`,
        // and `FB_VRAM_LOCK` serializes all `/dev/fb0` and DRM VRAM accesses.
        unsafe {
            write_vram_volatile(base.add(dst_off), &src[src_off..src_end]);
        }
    }
    true
}

/// Little-endian DRM XRGB8888 and ARGB8888 both store B, G, R, X/A.
/// Only RGB GOP needs a swap. Preserve green and the fourth byte verbatim.
#[inline]
fn bgra32_to_gop(pixels: &mut [u8], format: PixelFormat) {
    if format == PixelFormat::Rgb {
        for pixel in pixels.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
    }
}

/// Blit a BGRA32 viewport directly into the UEFI GOP framebuffer from a non-contiguous
/// pixel source (e.g. a paged DRM dumb buffer backed by 4 KiB physical frames).
/// Each read must fill the requested slice. A short read fails the blit and
/// leaves the cache invalid so the next frame repaints every visible row.
pub fn blit_bgra32_reader<F>(
    width: u32,
    height: u32,
    src_pitch: u32,
    start_off: usize,
    total_len: usize,
    read_at: F,
) -> bool
where
    F: FnMut(usize, &mut [u8]) -> usize,
{
    if width == 0 || height == 0 || src_pitch == 0 {
        return false;
    }
    let Some(ap) = fb_aperture_snapshot() else {
        return false;
    };
    if ap.stride == 0 {
        return false;
    }
    let _vram_guard = FB_VRAM_LOCK.lock();
    // SAFETY: The snapshot names the validated GOP aperture and we hold FB_VRAM_LOCK.
    unsafe { blit_bgra32_rows(ap, width, height, src_pitch, start_off, total_len, read_at) }
}

/// # Safety
/// `ap` must describe a writable framebuffer for the duration of the blit.
/// The caller must hold `FB_VRAM_LOCK` to serialize VRAM access and cache updates.
unsafe fn blit_bgra32_rows<F>(
    ap: FbAperture,
    width: u32,
    height: u32,
    src_pitch: u32,
    start_off: usize,
    total_len: usize,
    mut read_at: F,
) -> bool
where
    F: FnMut(usize, &mut [u8]) -> usize,
{
    let copy_w = (width.min(ap.width) as usize).saturating_mul(4);
    let copy_h = height.min(ap.height) as usize;
    let src_stride = src_pitch as usize;
    let dst_stride = ap.stride as usize;
    let base = ap.fb_base as *mut u8;
    if copy_w <= DRM_BLIT_MAX_ROW_BYTES && copy_h <= DRM_BLIT_MAX_ROWS {
        let mut cache = DRM_BLIT_ROW_CACHE.lock();
        // Hash source bytes, but reuse them only for the same GOP target and format.
        // Leave the cache invalid if any row fails to arrive in full.
        let reuse = cache.target.take() == Some(ap)
            && cache.width_bytes == copy_w
            && cache.height_rows == copy_h;
        for y in 0..copy_h {
            let Some(src_off) = y
                .checked_mul(src_stride)
                .and_then(|o| o.checked_add(start_off))
            else {
                return false;
            };
            let dst_off = y.saturating_mul(dst_stride);
            let Some(src_end) = src_off.checked_add(copy_w) else {
                return false;
            };
            let Some(dst_end) = dst_off.checked_add(copy_w) else {
                return false;
            };
            if src_end > total_len || dst_end > ap.fb_size {
                return false;
            }
            if read_at(src_off, &mut cache.row_buf[..copy_w]) != copy_w {
                return false;
            }
            let (h1, h2) = hash_row_128(&cache.row_buf[..copy_w]);
            if reuse && cache.h1[y] == h1 && cache.h2[y] == h2 {
                continue;
            }
            cache.h1[y] = h1;
            cache.h2[y] = h2;
            bgra32_to_gop(&mut cache.row_buf[..copy_w], ap.pixel_format);
            // SAFETY: `dst_off + copy_w <= ap.fb_size` and `FB_VRAM_LOCK` serializes
            // all `/dev/fb0` and DRM VRAM writes.
            unsafe {
                ptr::copy_nonoverlapping(cache.row_buf.as_ptr(), base.add(dst_off), copy_w);
            }
        }
        cache.target = Some(ap);
        cache.width_bytes = copy_w;
        cache.height_rows = copy_h;
        return true;
    }
    invalidate_drm_blit_cache();
    let mut chunk_buf = [0u8; 4096];
    for y in 0..copy_h {
        let Some(src_off) = y
            .checked_mul(src_stride)
            .and_then(|o| o.checked_add(start_off))
        else {
            return false;
        };
        let dst_off = y.saturating_mul(dst_stride);
        let Some(src_end) = src_off.checked_add(copy_w) else {
            return false;
        };
        let Some(dst_end) = dst_off.checked_add(copy_w) else {
            return false;
        };
        if src_end > total_len || dst_end > ap.fb_size {
            return false;
        }
        // Stage wide/tall rows through a bounded RAM buffer and commit via
        // volatile MMIO writes so we never construct `&mut [u8]` over VRAM.
        let mut x = 0usize;
        while x < copy_w {
            let chunk = (copy_w - x).min(chunk_buf.len());
            let pixels = &mut chunk_buf[..chunk];
            if read_at(src_off + x, pixels) != chunk {
                return false;
            }
            bgra32_to_gop(pixels, ap.pixel_format);
            // SAFETY: `dst_off + x + chunk <= ap.fb_size` and `FB_VRAM_LOCK` is held.
            unsafe { write_vram_volatile(base.add(dst_off + x), pixels) };
            x += chunk;
        }
    }
    true
}

/// Render formatted text. The caller holds the display (`with_display`).
pub(crate) fn write_args(args: fmt::Arguments) {
    if GRAPHICS_MODE.load(Ordering::Acquire) || DRM_SCANOUT_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let mut writer = WRITER.lock();
    #[cfg(target_os = "none")]
    {
        writer.write_fmt_rate_limited(args, read_tsc);
    }
    #[cfg(not(target_os = "none"))]
    {
        use core::fmt::Write;
        // A formatting error must not panic while the display is held.
        let _ = writer.write_fmt(args);
        if writer.redraw_pending {
            let now = read_tsc();
            if writer.scroll_flush_due(now) {
                writer.flush_dirty_vram(now);
            }
        }
    }
}

/// Non-blocking 60 Hz flush of any coalesced scroll updates (safe for process-
/// context tail hooks: one Relaxed load when clean, never spins on contention).
#[inline]
pub fn flush_if_due() {
    if GRAPHICS_MODE.load(Ordering::Relaxed)
        || DRM_SCANOUT_ACTIVE.load(Ordering::Relaxed)
        || !FB_DIRTY.load(Ordering::Relaxed)
        || !FB_INITIALIZED.load(Ordering::Relaxed)
    {
        return;
    }
    let now = read_tsc();
    if !flush_interval_elapsed(now, LAST_FLUSH_TSC.load(Ordering::Relaxed)) {
        return;
    }
    let _ = crate::vga_buffer::try_with_display(|| {
        if let Some(mut writer) = WRITER.try_lock() {
            // Another CPU may have completed a flush and dirtied the
            // display again while we were acquiring the display lock.
            let now = read_tsc();
            if writer.redraw_pending && writer.scroll_flush_due(now) {
                writer.flush_dirty_vram(now);
            }
        }
    });
}

/// Synchronously flush any pending framebuffer scroll updates (used on clean
/// shutdown / PID 1 exit).
pub fn flush_now() {
    if GRAPHICS_MODE.load(Ordering::Acquire)
        || DRM_SCANOUT_ACTIVE.load(Ordering::Acquire)
        || !FB_DIRTY.load(Ordering::Acquire)
        || !FB_INITIALIZED.load(Ordering::Acquire)
    {
        return;
    }
    let _ = crate::vga_buffer::with_display(|| {
        let mut writer = WRITER.lock();
        writer.flush_dirty_vram(read_tsc());
    });
}

/// Best-effort non-blocking framebuffer flush for panic paths (never spins if
/// another CPU or interrupted context holds the display lock).
pub(crate) fn flush_for_panic() {
    if !FB_DIRTY.load(Ordering::Acquire) || !FB_INITIALIZED.load(Ordering::Acquire) {
        return;
    }
    let _ = crate::vga_buffer::try_with_display(|| {
        if let Some(mut writer) = WRITER.try_lock() {
            writer.flush_dirty_vram(read_tsc());
        }
    });
}

// ============================================================================
// 8x16 Bitmap Font
// ============================================================================

/// Get font bitmap for a character (8x16 pixels)
fn get_font_bitmap(c: char) -> [u8; CHAR_HEIGHT] {
    let idx = c as usize;
    if (0x20..0x7f).contains(&idx) {
        FONT_8X16[idx - 0x20]
    } else {
        FONT_8X16[0] // Space for unknown characters
    }
}

/// 8x16 bitmap font for ASCII characters 0x20-0x7E
/// Each character is 16 bytes, one byte per row (8 pixels)
static FONT_8X16: [[u8; 16]; 95] = [
    // 0x20 ' ' (space)
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x21 '!'
    [
        0x00, 0x00, 0x18, 0x3C, 0x3C, 0x3C, 0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x22 '"'
    [
        0x00, 0x66, 0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x23 '#'
    [
        0x00, 0x00, 0x00, 0x6C, 0x6C, 0xFE, 0x6C, 0x6C, 0x6C, 0xFE, 0x6C, 0x6C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x24 '$'
    [
        0x18, 0x18, 0x7C, 0xC6, 0xC2, 0xC0, 0x7C, 0x06, 0x06, 0x86, 0xC6, 0x7C, 0x18, 0x18, 0x00,
        0x00,
    ],
    // 0x25 '%'
    [
        0x00, 0x00, 0x00, 0x00, 0xC2, 0xC6, 0x0C, 0x18, 0x30, 0x60, 0xC6, 0x86, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x26 '&'
    [
        0x00, 0x00, 0x38, 0x6C, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0xCC, 0xCC, 0x76, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x27 '''
    [
        0x00, 0x30, 0x30, 0x30, 0x60, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x28 '('
    [
        0x00, 0x00, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x29 ')'
    [
        0x00, 0x00, 0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x2A '*'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x2B '+'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x2C ','
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x18, 0x30, 0x00, 0x00,
        0x00,
    ],
    // 0x2D '-'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFE, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x2E '.'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x2F '/'
    [
        0x00, 0x00, 0x00, 0x00, 0x02, 0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x80, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x30 '0'
    [
        0x00, 0x00, 0x38, 0x6C, 0xC6, 0xC6, 0xD6, 0xD6, 0xC6, 0xC6, 0x6C, 0x38, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x31 '1'
    [
        0x00, 0x00, 0x18, 0x38, 0x78, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x32 '2'
    [
        0x00, 0x00, 0x7C, 0xC6, 0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0xC6, 0xFE, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x33 '3'
    [
        0x00, 0x00, 0x7C, 0xC6, 0x06, 0x06, 0x3C, 0x06, 0x06, 0x06, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x34 '4'
    [
        0x00, 0x00, 0x0C, 0x1C, 0x3C, 0x6C, 0xCC, 0xFE, 0x0C, 0x0C, 0x0C, 0x1E, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x35 '5'
    [
        0x00, 0x00, 0xFE, 0xC0, 0xC0, 0xC0, 0xFC, 0x06, 0x06, 0x06, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x36 '6'
    [
        0x00, 0x00, 0x38, 0x60, 0xC0, 0xC0, 0xFC, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x37 '7'
    [
        0x00, 0x00, 0xFE, 0xC6, 0x06, 0x06, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x30, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x38 '8'
    [
        0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x39 '9'
    [
        0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0x7E, 0x06, 0x06, 0x06, 0x0C, 0x78, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x3A ':'
    [
        0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x3B ';'
    [
        0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x3C '<'
    [
        0x00, 0x00, 0x00, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x3D '='
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x3E '>'
    [
        0x00, 0x00, 0x00, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x3F '?'
    [
        0x00, 0x00, 0x7C, 0xC6, 0xC6, 0x0C, 0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x40 '@'
    [
        0x00, 0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xDE, 0xDE, 0xDE, 0xDC, 0xC0, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x41 'A'
    [
        0x00, 0x00, 0x10, 0x38, 0x6C, 0xC6, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0xC6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x42 'B'
    [
        0x00, 0x00, 0xFC, 0x66, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x66, 0x66, 0xFC, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x43 'C'
    [
        0x00, 0x00, 0x3C, 0x66, 0xC2, 0xC0, 0xC0, 0xC0, 0xC0, 0xC2, 0x66, 0x3C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x44 'D'
    [
        0x00, 0x00, 0xF8, 0x6C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x6C, 0xF8, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x45 'E'
    [
        0x00, 0x00, 0xFE, 0x66, 0x62, 0x68, 0x78, 0x68, 0x60, 0x62, 0x66, 0xFE, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x46 'F'
    [
        0x00, 0x00, 0xFE, 0x66, 0x62, 0x68, 0x78, 0x68, 0x60, 0x60, 0x60, 0xF0, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x47 'G'
    [
        0x00, 0x00, 0x3C, 0x66, 0xC2, 0xC0, 0xC0, 0xDE, 0xC6, 0xC6, 0x66, 0x3A, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x48 'H'
    [
        0x00, 0x00, 0xC6, 0xC6, 0xC6, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x49 'I'
    [
        0x00, 0x00, 0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x4A 'J'
    [
        0x00, 0x00, 0x1E, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0xCC, 0xCC, 0xCC, 0x78, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x4B 'K'
    [
        0x00, 0x00, 0xE6, 0x66, 0x66, 0x6C, 0x78, 0x78, 0x6C, 0x66, 0x66, 0xE6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x4C 'L'
    [
        0x00, 0x00, 0xF0, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x62, 0x66, 0xFE, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x4D 'M'
    [
        0x00, 0x00, 0xC6, 0xEE, 0xFE, 0xFE, 0xD6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x4E 'N'
    [
        0x00, 0x00, 0xC6, 0xE6, 0xF6, 0xFE, 0xDE, 0xCE, 0xC6, 0xC6, 0xC6, 0xC6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x4F 'O'
    [
        0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x50 'P'
    [
        0x00, 0x00, 0xFC, 0x66, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x60, 0xF0, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x51 'Q'
    [
        0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xD6, 0xDE, 0x7C, 0x0C, 0x0E, 0x00,
        0x00,
    ],
    // 0x52 'R'
    [
        0x00, 0x00, 0xFC, 0x66, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x66, 0xE6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x53 'S'
    [
        0x00, 0x00, 0x7C, 0xC6, 0xC6, 0x60, 0x38, 0x0C, 0x06, 0xC6, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x54 'T'
    [
        0x00, 0x00, 0x7E, 0x7E, 0x5A, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x55 'U'
    [
        0x00, 0x00, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x56 'V'
    [
        0x00, 0x00, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x10, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x57 'W'
    [
        0x00, 0x00, 0xC6, 0xC6, 0xC6, 0xC6, 0xD6, 0xD6, 0xD6, 0xFE, 0xEE, 0x6C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x58 'X'
    [
        0x00, 0x00, 0xC6, 0xC6, 0x6C, 0x7C, 0x38, 0x38, 0x7C, 0x6C, 0xC6, 0xC6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x59 'Y'
    [
        0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x5A 'Z'
    [
        0x00, 0x00, 0xFE, 0xC6, 0x86, 0x0C, 0x18, 0x30, 0x60, 0xC2, 0xC6, 0xFE, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x5B '['
    [
        0x00, 0x00, 0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x5C '\'
    [
        0x00, 0x00, 0x00, 0x80, 0xC0, 0xE0, 0x70, 0x38, 0x1C, 0x0E, 0x06, 0x02, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x5D ']'
    [
        0x00, 0x00, 0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x5E '^'
    [
        0x10, 0x38, 0x6C, 0xC6, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x5F '_'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0x00,
        0x00,
    ],
    // 0x60 '`'
    [
        0x30, 0x30, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x61 'a'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x78, 0x0C, 0x7C, 0xCC, 0xCC, 0xCC, 0x76, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x62 'b'
    [
        0x00, 0x00, 0xE0, 0x60, 0x60, 0x78, 0x6C, 0x66, 0x66, 0x66, 0x66, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x63 'c'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x7C, 0xC6, 0xC0, 0xC0, 0xC0, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x64 'd'
    [
        0x00, 0x00, 0x1C, 0x0C, 0x0C, 0x3C, 0x6C, 0xCC, 0xCC, 0xCC, 0xCC, 0x76, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x65 'e'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x7C, 0xC6, 0xFE, 0xC0, 0xC0, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x66 'f'
    [
        0x00, 0x00, 0x38, 0x6C, 0x64, 0x60, 0xF0, 0x60, 0x60, 0x60, 0x60, 0xF0, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x67 'g'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x76, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0x7C, 0x0C, 0xCC, 0x78,
        0x00,
    ],
    // 0x68 'h'
    [
        0x00, 0x00, 0xE0, 0x60, 0x60, 0x6C, 0x76, 0x66, 0x66, 0x66, 0x66, 0xE6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x69 'i'
    [
        0x00, 0x00, 0x18, 0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x6A 'j'
    [
        0x00, 0x00, 0x06, 0x06, 0x00, 0x0E, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x66, 0x66, 0x3C,
        0x00,
    ],
    // 0x6B 'k'
    [
        0x00, 0x00, 0xE0, 0x60, 0x60, 0x66, 0x6C, 0x78, 0x78, 0x6C, 0x66, 0xE6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x6C 'l'
    [
        0x00, 0x00, 0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x6D 'm'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xD6, 0xD6, 0xD6, 0xC6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x6E 'n'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0xDC, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x6F 'o'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x70 'p'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0xDC, 0x66, 0x66, 0x66, 0x66, 0x66, 0x7C, 0x60, 0x60, 0xF0,
        0x00,
    ],
    // 0x71 'q'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x76, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0x7C, 0x0C, 0x0C, 0x1E,
        0x00,
    ],
    // 0x72 'r'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0xDC, 0x76, 0x66, 0x60, 0x60, 0x60, 0xF0, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x73 's'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x7C, 0xC6, 0x60, 0x38, 0x0C, 0xC6, 0x7C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x74 't'
    [
        0x00, 0x00, 0x10, 0x30, 0x30, 0xFC, 0x30, 0x30, 0x30, 0x30, 0x36, 0x1C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x75 'u'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0x76, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x76 'v'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x77 'w'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0xC6, 0xC6, 0xD6, 0xD6, 0xD6, 0xFE, 0x6C, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x78 'x'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0xC6, 0x6C, 0x38, 0x38, 0x38, 0x6C, 0xC6, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x79 'y'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7E, 0x06, 0x0C, 0xF8,
        0x00,
    ],
    // 0x7A 'z'
    [
        0x00, 0x00, 0x00, 0x00, 0x00, 0xFE, 0xCC, 0x18, 0x30, 0x60, 0xC6, 0xFE, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x7B '{'
    [
        0x00, 0x00, 0x0E, 0x18, 0x18, 0x18, 0x70, 0x18, 0x18, 0x18, 0x18, 0x0E, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x7C '|'
    [
        0x00, 0x00, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x7D '}'
    [
        0x00, 0x00, 0x70, 0x18, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x18, 0x18, 0x70, 0x00, 0x00, 0x00,
        0x00,
    ],
    // 0x7E '~'
    [
        0x00, 0x00, 0x76, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ],
];

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::boxed::Box;
    use std::vec;

    #[test]
    fn drm_cached_rows_follow_gop_format_and_skip_unchanged_pixels() {
        let _vram_guard = FB_VRAM_LOCK.lock();
        invalidate_drm_blit_cache();
        let mut vram = [0xCCu8; 24];
        let mut ap = FbAperture {
            fb_base: vram.as_mut_ptr() as u64,
            fb_size: vram.len(),
            width: 2,
            height: 2,
            stride: 12,
            pixel_format: PixelFormat::Rgb,
            phys_base: 0,
        };
        // A three-pixel viewport starts one pixel into each padded source row.
        // GOP clips the third column and third row, leaving its own padding intact.
        let mut src = [0xEEu8; 60];
        src[4..12].copy_from_slice(&[0x0B, 0x22, 0xE1, 0x44, 0xD2, 0x55, 0x0C, 0xFF]);
        src[24..32].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        // SAFETY: The mock aperture covers live, exclusively owned RAM under FB_VRAM_LOCK.
        let draw = |ap, src: &[u8]| unsafe {
            blit_bgra32_rows(ap, 3, 3, 20, 4, src.len(), |off, dst| {
                dst.copy_from_slice(&src[off..off + dst.len()]);
                dst.len()
            })
        };
        assert!(draw(ap, &src));
        assert_eq!(
            &vram[..8],
            &[0xE1, 0x22, 0x0B, 0x44, 0x0C, 0x55, 0xD2, 0xFF]
        );
        assert_eq!(&vram[12..20], &[3, 2, 1, 4, 7, 6, 5, 8]);
        assert_eq!(&vram[8..12], &[0xCC; 4]);
        assert_eq!(&vram[20..], &[0xCC; 4]);

        // A sentinel distinguishes a cache hit from a second identical write.
        vram[0] = 0x99;
        src[24] = 0x81;
        assert!(draw(ap, &src));
        assert_eq!(vram[0], 0x99);
        assert_eq!(&vram[12..16], &[3, 2, 0x81, 4]);

        // Identical source bytes must be presented again when the format changes.
        ap.pixel_format = PixelFormat::Bgr;
        assert!(draw(ap, &src));
        assert_eq!(&vram[..8], &src[4..12]);
        assert_eq!(&vram[12..20], &src[24..32]);

        // A short read must neither replay old staging bytes nor leave a cache hit.
        vram[0] = 0x99;
        // SAFETY: The same mock aperture and VRAM lock remain live.
        assert!(!unsafe {
            blit_bgra32_rows(ap, 3, 3, 20, 4, src.len(), |_, dst| {
                dst[0] = 0xFF;
                1
            })
        });
        assert_eq!(vram[0], 0x99);
        assert!(draw(ap, &src));
        assert_eq!(&vram[..8], &src[4..12]);
        invalidate_drm_blit_cache();
    }

    #[test]
    fn drm_wide_rows_convert_each_chunk_including_the_last_pixel() {
        let _vram_guard = FB_VRAM_LOCK.lock();
        let width = DRM_BLIT_MAX_ROW_BYTES / 4 + 1;
        let row_bytes = width * 4;
        let mut vram = vec![0xCCu8; row_bytes + 4];
        let src = [0x12, 0x34, 0xAB, 0x56];
        for (pixel_format, expected) in [
            (PixelFormat::Rgb, [0xAB, 0x34, 0x12, 0x56]),
            (PixelFormat::Bgr, src),
        ] {
            let ap = FbAperture {
                fb_base: vram.as_mut_ptr() as u64,
                fb_size: vram.len(),
                width: width as u32,
                height: 1,
                stride: vram.len() as u32,
                pixel_format,
                phys_base: 0,
            };
            // SAFETY: The mock aperture covers the live vector under FB_VRAM_LOCK.
            assert!(unsafe {
                blit_bgra32_rows(ap, ap.width, 1, row_bytes as u32, 0, row_bytes, |_, dst| {
                    for pixel in dst.chunks_exact_mut(4) {
                        pixel.copy_from_slice(&src);
                    }
                    dst.len()
                })
            });
            assert!(vram[..row_bytes].chunks_exact(4).all(|p| p == expected));
            assert_eq!(&vram[row_bytes..], &[0xCC; 4]);
        }
    }

    #[test]
    fn gop_console_glyph_and_clear_use_channel_byte_order() {
        let mut vram = [u32::MAX; CHAR_WIDTH * CHAR_HEIGHT];
        let mut writer = Box::new(FramebufferWriter::new());
        writer.fb_base = vram.as_mut_ptr() as u64;
        writer.width = CHAR_WIDTH as u32;
        writer.height = CHAR_HEIGHT as u32;
        writer.stride = writer.width * 4;
        writer.max_col = 1;
        writer.max_row = 1;
        writer.fb_size = vram.len() * 4;
        writer.initialized = true;

        for (format, red, blue) in [
            (PixelFormat::Rgb, [0xAA, 0, 0, 0], [0, 0, 0xAA, 0]),
            (PixelFormat::Bgr, [0, 0, 0xAA, 0], [0xAA, 0, 0, 0]),
        ] {
            writer.pixel_format = format;
            for (sgr, fg, bg) in [("\x1b[31;44m", red, blue), ("\x1b[34;41m", blue, red)] {
                writer.write_string(sgr);
                writer.clear_screen();
                assert!(vram.iter().all(|p| p.to_ne_bytes() == bg));
                writer.write_byte(b'A');
                for (row, &bits) in get_font_bitmap('A').iter().enumerate() {
                    for col in 0..CHAR_WIDTH {
                        let expected = if bits & (0x80 >> col) != 0 { fg } else { bg };
                        assert_eq!(vram[row * CHAR_WIDTH + col].to_ne_bytes(), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn shadow_ring_scroll_and_diff_flush_renders_exact_pixels() {
        // 4 columns x 3 rows => 32 x 48 pixels (RGB).
        let width = 32u32;
        let height = 48u32;
        let stride = width;
        let mut vram = vec![0u32; (stride * height) as usize];

        let mut writer = Box::new(FramebufferWriter::new());
        writer.fb_base = vram.as_mut_ptr() as u64;
        writer.width = width;
        writer.height = height;
        writer.stride = stride * 4;
        writer.pixel_format = PixelFormat::Rgb;
        writer.max_col = (width as usize) / CHAR_WIDTH;
        writer.max_row = (height as usize) / CHAR_HEIGHT;
        writer.fb_size = vram.len() * 4;
        writer.initialized = true;
        writer.clear_screen();

        // Write 4 lines into a 3-row viewport: triggers 2 coalesced scrolls
        // without touching VRAM until flush_dirty_vram().
        writer.write_string("AA\nBB\nCC\nDD");
        assert!(
            writer.redraw_pending,
            "scrolling must defer VRAM redraw into the shadow cell ring"
        );
        // Logical visible rows after scrolling twice: row 0 = "CC", row 1 = "DD", row 2 = "  ".
        // Wait: "AA\n" -> row 1; "BB\n" -> row 2; "CC\n" -> scrolls once (row 0="BB", row 1="CC", row 2="");
        // then "DD" lands on row 2 => visible rows are ["BB  ", "CC  ", "DD  "].
        let r0 = writer.logical_to_ring_row(0);
        let r1 = writer.logical_to_ring_row(1);
        let r2 = writer.logical_to_ring_row(2);
        assert_eq!(&writer.cells[r0][..4], b"BB  ");
        assert_eq!(&writer.cells[r1][..4], b"CC  ");
        assert_eq!(&writer.cells[r2][..4], b"DD  ");

        // Flush diff into mock VRAM and verify exact glyph pixels for row 0 ('B')
        // and row 2 ('D'), and clean blank pixels for col 2..4.
        writer.flush_dirty_vram(SCROLL_FLUSH_MIN_TSC);
        assert!(!writer.redraw_pending);
        assert_eq!(&writer.presented[0][..4], b"BB  ");
        assert_eq!(&writer.presented[1][..4], b"CC  ");
        assert_eq!(&writer.presented[2][..4], b"DD  ");

        let check_glyph = |ch: char, char_col: usize, char_row: usize| {
            let bitmap = get_font_bitmap(ch);
            for (gy, &bits) in bitmap.iter().enumerate() {
                for gx in 0..CHAR_WIDTH {
                    let px = char_col * CHAR_WIDTH + gx;
                    let py = char_row * CHAR_HEIGHT + gy;
                    let expected = if (bits >> (7 - gx)) & 1 != 0 {
                        [0xAA, 0xAA, 0xAA, 0]
                    } else {
                        [0; 4]
                    };
                    assert_eq!(
                        vram[py * (stride as usize) + px].to_ne_bytes(),
                        expected,
                        "pixel mismatch for '{}' at cell ({},{}) offset ({},{})",
                        ch,
                        char_col,
                        char_row,
                        gx,
                        gy
                    );
                }
            }
        };
        check_glyph('B', 0, 0);
        check_glyph('B', 1, 0);
        check_glyph(' ', 2, 0);
        check_glyph('C', 0, 1);
        check_glyph('D', 0, 2);
        check_glyph('D', 1, 2);
        check_glyph(' ', 2, 2);

        // Erase, reset and erase-from-home collapse into one repaint. Even
        // an intervening character must not reach VRAM before the flush.
        let last = writer.last_flush_tsc;
        assert!(!flush_interval_elapsed(last - 1, last));
        assert!(!flush_interval_elapsed(
            last + SCROLL_FLUSH_MIN_TSC - 1,
            last
        ));
        assert!(flush_interval_elapsed(last + SCROLL_FLUSH_MIN_TSC, last));
        let prior = vram.clone();
        for seq in ["\x1b[2J", "\x1b[3J", "\x1bc", "\x1b[H\x1b[J"] {
            writer.write_string(seq);
            writer.write_byte(b'X');
            assert_eq!(vram, prior);
        }
        writer.write_string("\x1b[41m\x1b[2J\x1b[32mA\x1b[0mB");
        assert_eq!(vram, prior);
        assert!(writer.redraw_pending);
        assert_eq!((writer.row, writer.col), (0, 2));
        writer.flush_dirty_vram(2 * SCROLL_FLUSH_MIN_TSC);
        assert_eq!(&writer.presented[0][..4], b"AB  ");
        assert_eq!(&writer.presented[1][..4], b"    ");
        assert_eq!(writer.presented_styles[0][0], 0x12);
        assert_eq!(writer.presented_styles[0][1], DEFAULT_STYLE);
        assert!(vram[CHAR_WIDTH * 2..CHAR_WIDTH * 4]
            .iter()
            .all(|&p| p.to_ne_bytes() == [0xAA, 0, 0, 0]));
        assert!(vram.contains(&ANSI_PALETTE[2]));
        assert!(vram.contains(&ANSI_PALETTE[FG_INDEX as usize]));
        assert!(!writer.redraw_pending);
        writer.clear_screen();
        assert!(vram.iter().all(|&p| p == ANSI_PALETTE[BG_INDEX as usize]));
    }

    #[test]
    fn bootloader1_above_4gib_framebuffer_is_deferred_until_relocate() {
        // Below 1 GiB -> high-half direct map.
        assert_eq!(
            early_access_strategy(0x1000_0000, 0x0040_0000),
            Some(EarlyFramebufferAccess::HighHalfDirectMap(
                0x1000_0000 + PHYS_OFFSET
            ))
        );
        // Between 1 GiB and 4 GiB -> low identity map.
        assert_eq!(
            early_access_strategy(0x8000_0000, 0x0040_0000),
            Some(EarlyFramebufferAccess::LowIdentityMap(0x8000_0000))
        );
        // Straddling 4 GiB -> deferred.
        assert_eq!(
            early_access_strategy(0xFFFF_F000, 0x2000),
            Some(EarlyFramebufferAccess::DeferredUntilRelocate)
        );
        // 64-bit BAR at 256 GiB -> deferred.
        assert_eq!(
            early_access_strategy(0x40_0000_0000, 0x0040_0000),
            Some(EarlyFramebufferAccess::DeferredUntilRelocate)
        );
        // Overflow -> rejected.
        assert_eq!(early_access_strategy(u64::MAX - 16, 64), None);

        // Straddling 1 GiB (e.g. 0x3F80_0000 with 16 MiB aperture and 3 MiB drawn):
        // early_access_strategy picks LowIdentityMap, so needs_relocation() MUST be
        // true even though phys + drawn <= 1 GiB.
        assert_eq!(
            early_access_strategy(0x3F80_0000, 0x0100_0000),
            Some(EarlyFramebufferAccess::LowIdentityMap(0x3F80_0000))
        );
        {
            let mut straddle_writer = Box::new(FramebufferWriter::new());
            straddle_writer.fb_base = 0x3F80_0000;
            straddle_writer.width = 32;
            straddle_writer.height = 48;
            straddle_writer.stride = 32 * 4;
            straddle_writer.fb_size = 32 * 48 * 4;
            straddle_writer.initialized = true;
            straddle_writer.uses_low_identity = true;
            assert!(straddle_writer.needs_relocation());
            // Relocating to the dedicated high-half MMIO window (0xFFFFFFFF64000000,
            // below PHYS_OFFSET) must clear `needs_relocation()`.
            assert!(straddle_writer.activate_relocated(0xFFFF_FFFF_6400_0000, 32 * 48 * 4));
            assert!(!straddle_writer.needs_relocation());
        }

        // Initializing a writer with an unmapped 64-bit physical BAR must NOT
        // dereference `info.base` (which would fault in this hosted process);
        // it must record geometry and wait for `activate_relocated()`.
        let width = 32u32;
        let height = 48u32;
        let stride = width;
        let fb_bytes = (stride * height * 4) as usize;
        let info = FramebufferInfo {
            base: 0x40_0000_0000,
            size: fb_bytes,
            width,
            height,
            stride,
            pixel_format: PixelFormat::Rgb,
        };
        let mut writer = Box::new(FramebufferWriter::new());
        writer.init(&info);
        assert!(
            !writer.is_initialized(),
            "above-4GiB framebuffer must not activate before high-half relocation"
        );
        assert!(writer.is_deferred());
        assert!(writer.needs_relocation());
        assert_eq!(writer.fb_base, 0);

        // A mapping smaller than the required drawn byte size (`stride * height * 4`)
        // must be rejected without activating or touching VRAM.
        let mut vram = vec![0xDEAD_BEEFu32; (stride * height) as usize];
        assert!(
            !writer.activate_relocated(vram.as_mut_ptr() as u64, fb_bytes - 1),
            "activate_relocated must reject mappings smaller than required byte size"
        );
        assert!(!writer.is_initialized());
        assert!(writer.is_deferred());

        // Once relocated to a mapped high-half buffer of full byte size, the
        // writer activates, clears VRAM, and draws normally.
        assert!(writer.activate_relocated(vram.as_mut_ptr() as u64, fb_bytes));
        assert!(writer.is_initialized());
        assert!(!writer.is_deferred());
        assert!(!writer.needs_relocation());
        assert!(vram.iter().all(|&p| p == ANSI_PALETTE[BG_INDEX as usize]));

        writer.write_string("OK");
        assert!(vram.contains(&ANSI_PALETTE[FG_INDEX as usize]));
    }

    #[test]
    fn ansi_clear_burst_coalesces_128_resets_to_single_vram_flush() {
        // 8 columns x 4 rows => 64 x 64 pixels (RGB).
        let width = 64u32;
        let height = 64u32;
        let stride = width;
        let mut vram = vec![0u32; (stride * height) as usize];

        let mut writer = Box::new(FramebufferWriter::new());
        writer.fb_base = vram.as_mut_ptr() as u64;
        writer.width = width;
        writer.height = height;
        writer.stride = stride * 4;
        writer.pixel_format = PixelFormat::Rgb;
        writer.max_col = (width as usize) / CHAR_WIDTH;
        writer.max_row = (height as usize) / CHAR_HEIGHT;
        writer.fb_size = vram.len() * 4;
        writer.initialized = true;
        writer.last_flush_tsc = 1_000;

        // Seed initial visible content across a scroll and flush it to VRAM.
        writer.write_fmt_rate_limited(format_args!("INIT\nLINE2\nLINE3\nLINE4\nLINE5"), || {
            1_000 + SCROLL_FLUSH_MIN_TSC
        });
        assert!(!writer.redraw_pending);
        assert_eq!(writer.flush_count, 1);
        let snapshot_before_burst = vram.clone();

        // Feed 128 `ESC c` full-reset sequences via `write_fmt_rate_limited`
        // while staying inside a single rate-limit window: every clear must
        // coalesce in RAM with zero internal `flush_dirty_vram` calls and zero
        // intermediate VRAM writes.
        let base_tsc = writer.last_flush_tsc;
        for step in 0..128usize {
            let now = base_tsc + (step as u64);
            writer.write_fmt_rate_limited(format_args!("\x1bc"), || now);
            assert_eq!(
                writer.flush_count, 1,
                "ESC c burst step {step} must not trigger an internal VRAM flush"
            );
            assert_eq!(
                vram, snapshot_before_burst,
                "ESC c burst step {step} must not repaint VRAM before flush interval elapses"
            );
        }
        assert!(writer.redraw_pending);

        // Apply deferred SGR colors while still inside the window (still no
        // internal flush), then cross the rate-limit interval to trigger
        // exactly one coalesced VRAM flush inside `write_fmt_rate_limited`.
        writer.write_fmt_rate_limited(format_args!("\x1b[44m\x1b[2J\x1b[33mZ\x1b[0m"), || {
            base_tsc + SCROLL_FLUSH_MIN_TSC - 1
        });
        assert_eq!(writer.flush_count, 1);
        assert_eq!(vram, snapshot_before_burst);

        writer.write_fmt_rate_limited(format_args!("!"), || base_tsc + SCROLL_FLUSH_MIN_TSC);

        assert_eq!(
            writer.flush_count, 2,
            "128 ESC c sequences must coalesce into exactly one additional internal VRAM flush"
        );
        assert!(!writer.redraw_pending);
        assert_eq!(writer.blank_rows & ((1u128 << writer.max_row) - 1), 0);
        assert_eq!(&writer.presented[0][..3], b"Z! ");
        assert_eq!(writer.presented_styles[0][0], (4 << 4) | 3);
        assert_eq!(writer.presented_styles[0][1], DEFAULT_STYLE);
        assert!(vram.contains(&encode_pixel(ANSI_PALETTE[3], PixelFormat::Rgb)));
        assert!(vram.contains(&encode_pixel(ANSI_PALETTE[4], PixelFormat::Rgb)));
    }
}
