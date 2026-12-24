//! Graphical UEFI GOP Boot Manager & Interactive Package Selector UI.
//!
//! Renders a double-buffered, flicker-free modern dark UI directly onto the
//! UEFI Graphics Output Protocol (GOP) linear framebuffer while keeping
//! `SimpleTextOutput` mirrored for serial consoles and headless CI gates.

use alloc::format;
use alloc::vec::Vec;
use uefi::proto::console::gop::{GraphicsOutput, PixelFormat as GopPixelFormat};
use uefi::table::boot::BootServices;

use crate::boot_config::BootRole;
use crate::font8x16::FONT_8X16;
use crate::{format_selected_components, BootConfig, MenuMode};

const CHAR_W: u32 = 8;

// Modern dark-slate palette (0xRRGGBB).
const COL_BG_TOP: u32 = 0x090F1E;
const COL_BG_BOT: u32 = 0x111A2E;
const COL_SHADOW: u32 = 0x050811;
const COL_CARD_BG: u32 = 0x141E33;
const COL_CARD_BORDER: u32 = 0x293954;
const COL_PANEL_BG: u32 = 0x0D1424;
const COL_PANEL_BORDER: u32 = 0x1E2D45;
const COL_FOOTER_BG: u32 = 0x0B1221;
const COL_ACCENT_L: u32 = 0x38BDF8; // Sky cyan
const COL_ACCENT_R: u32 = 0x818CF8; // Soft indigo
const COL_ROW_BG: u32 = 0x101829;
const COL_ROW_ACTIVE_BG: u32 = 0x1B3252;
const COL_ROW_ACTIVE_BORDER: u32 = 0x38BDF8;
const COL_PILL_BG: u32 = 0x1B2E4B;
const COL_PILL_FG: u32 = 0x7DD3FC;
const COL_PILL_DIM_BG: u32 = 0x1B253A;
const COL_PILL_DIM_FG: u32 = 0x94A3B8;
const COL_CHIP_BG: u32 = 0x16384C;
const COL_CHIP_FG: u32 = 0x67E8F9;
const COL_INSTALLED_BG: u32 = 0x123B2B;
const COL_INSTALLED_FG: u32 = 0x6EE7B7;
const COL_AMBER_BG: u32 = 0x422B0D;
const COL_AMBER_FG: u32 = 0xFCD34D;
const COL_TEXT_BRIGHT: u32 = 0xF8FAFC;
const COL_TEXT_PRIMARY: u32 = 0xE2E8F0;
const COL_TEXT_MUTED: u32 = 0x94A3B8;
const COL_TEXT_DIM: u32 = 0x64748B;
const COL_CHECK_ON: u32 = 0x0EA5E9;
const COL_CHECK_OFF_BG: u32 = 0x0F172A;
const COL_CHECK_OFF_BORDER: u32 = 0x475569;
const COL_BAR_TRACK: u32 = 0x1E293B;
const COL_BAR_FILL: u32 = 0x38BDF8;

/// Double-buffered UEFI GOP linear framebuffer canvas.
pub struct GuiCanvas {
    fb_base: *mut u8,
    fb_size: usize,
    width: u32,
    height: u32,
    stride: u32,
    is_bgr: bool,
    backbuf: Vec<u32>,
}

impl GuiCanvas {
    /// Discover the first linear RGB/BGR UEFI GOP framebuffer and allocate a
    /// backbuffer. Skips Blt-only GOP handles (e.g. OVMF virtio-gpu) without
    /// panicking and returns `None` if no linear GOP is available or suitable.
    pub fn try_init(boot_services: &BootServices) -> Option<Self> {
        let handles = boot_services.find_handles::<GraphicsOutput>().ok()?;
        for gop_handle in handles {
            let Ok(mut gop) = boot_services.open_protocol_exclusive::<GraphicsOutput>(gop_handle)
            else {
                continue;
            };

            let mode_info = gop.current_mode_info();
            let (width_u, height_u) = mode_info.resolution();
            let stride_u = mode_info.stride();

            let is_bgr = match mode_info.pixel_format() {
                GopPixelFormat::Bgr => true,
                GopPixelFormat::Rgb => false,
                GopPixelFormat::BltOnly | GopPixelFormat::Bitmask => continue,
            };

            if !(640..=4096).contains(&width_u)
                || !(480..=2160).contains(&height_u)
                || stride_u < width_u
            {
                continue;
            }

            let mut fb = gop.frame_buffer();
            let fb_base = fb.as_mut_ptr();
            let fb_size = fb.size();
            if fb_base.is_null() {
                continue;
            }

            let Some(required_bytes) = height_u
                .checked_mul(stride_u)
                .and_then(|v| v.checked_mul(4))
            else {
                continue;
            };
            if fb_size < required_bytes {
                continue;
            }

            let Ok(stride_u32) = u32::try_from(stride_u) else {
                continue;
            };
            let Some(pixel_count) = width_u.checked_mul(height_u) else {
                continue;
            };
            let mut backbuf = Vec::new();
            if backbuf.try_reserve_exact(pixel_count).is_err() {
                return None;
            }
            backbuf.resize(pixel_count, 0);

            return Some(Self {
                fb_base,
                fb_size,
                width: width_u as u32,
                height: height_u as u32,
                stride: stride_u32,
                is_bgr,
                backbuf,
            });
        }
        None
    }

    #[inline]
    fn encode_rgb(&self, rgb: u32) -> u32 {
        let r = (rgb >> 16) & 0xFF;
        let g = (rgb >> 8) & 0xFF;
        let b = rgb & 0xFF;
        if self.is_bgr {
            b | (g << 8) | (r << 16)
        } else {
            r | (g << 8) | (b << 16)
        }
    }

    #[inline]
    fn put_pixel_raw(&mut self, x: u32, y: u32, encoded: u32) {
        if x < self.width && y < self.height {
            let idx = (y as usize) * (self.width as usize) + (x as usize);
            self.backbuf[idx] = encoded;
        }
    }

    fn fill_rect(&mut self, x: u32, y: u32, w: u32, h: u32, rgb: u32) {
        if w == 0 || h == 0 || x >= self.width || y >= self.height {
            return;
        }
        let encoded = self.encode_rgb(rgb);
        let x_end = x.saturating_add(w).min(self.width) as usize;
        let y_end = y.saturating_add(h).min(self.height) as usize;
        let x_start = x as usize;
        let width = self.width as usize;
        for row in (y as usize)..y_end {
            let row_off = row * width;
            self.backbuf[row_off + x_start..row_off + x_end].fill(encoded);
        }
    }

    fn fill_vgradient(&mut self, x: u32, y: u32, w: u32, h: u32, top_rgb: u32, bot_rgb: u32) {
        if w == 0 || h == 0 || x >= self.width || y >= self.height {
            return;
        }
        let r0 = ((top_rgb >> 16) & 0xFF) as i32;
        let g0 = ((top_rgb >> 8) & 0xFF) as i32;
        let b0 = (top_rgb & 0xFF) as i32;
        let r1 = ((bot_rgb >> 16) & 0xFF) as i32;
        let g1 = ((bot_rgb >> 8) & 0xFF) as i32;
        let b1 = (bot_rgb & 0xFF) as i32;
        let denom = h.saturating_sub(1).max(1) as i32;
        let x_start = x as usize;
        let x_end = x.saturating_add(w).min(self.width) as usize;
        let y_end = y.saturating_add(h).min(self.height);
        let width = self.width as usize;
        for py in y..y_end {
            let t = (py - y) as i32;
            let r = (r0 + (r1 - r0) * t / denom) as u32;
            let g = (g0 + (g1 - g0) * t / denom) as u32;
            let b = (b0 + (b1 - b0) * t / denom) as u32;
            let encoded = self.encode_rgb((r << 16) | (g << 8) | b);
            let row_off = (py as usize) * width;
            self.backbuf[row_off + x_start..row_off + x_end].fill(encoded);
        }
    }

    fn fill_hgradient(&mut self, x: u32, y: u32, w: u32, h: u32, left_rgb: u32, right_rgb: u32) {
        if w == 0 || h == 0 || x >= self.width || y >= self.height {
            return;
        }
        let r0 = ((left_rgb >> 16) & 0xFF) as i32;
        let g0 = ((left_rgb >> 8) & 0xFF) as i32;
        let b0 = (left_rgb & 0xFF) as i32;
        let r1 = ((right_rgb >> 16) & 0xFF) as i32;
        let g1 = ((right_rgb >> 8) & 0xFF) as i32;
        let b1 = (right_rgb & 0xFF) as i32;
        let denom = w.saturating_sub(1).max(1) as i32;
        let x_end = x.saturating_add(w).min(self.width);
        let y_end = y.saturating_add(h).min(self.height);
        for px in x..x_end {
            let t = (px - x) as i32;
            let r = (r0 + (r1 - r0) * t / denom) as u32;
            let g = (g0 + (g1 - g0) * t / denom) as u32;
            let b = (b0 + (b1 - b0) * t / denom) as u32;
            let encoded = self.encode_rgb((r << 16) | (g << 8) | b);
            for py in y..y_end {
                self.put_pixel_raw(px, py, encoded);
            }
        }
    }

    fn draw_rect_outline(&mut self, x: u32, y: u32, w: u32, h: u32, rgb: u32) {
        if w < 2 || h < 2 {
            return;
        }
        self.fill_rect(x, y, w, 1, rgb);
        self.fill_rect(x, y.saturating_add(h - 1), w, 1, rgb);
        self.fill_rect(x, y, 1, h, rgb);
        self.fill_rect(x.saturating_add(w - 1), y, 1, h, rgb);
    }

    fn draw_glyph(&mut self, x: u32, y: u32, ch: u8, fg_encoded: u32, scale: u32) {
        let idx = if (0x20..=0x7E).contains(&ch) {
            (ch - 0x20) as usize
        } else {
            0
        };
        let glyph = &FONT_8X16[idx];
        let s = scale.max(1);
        for (row, &bits) in glyph.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            for col in 0..8u32 {
                if (bits & (0x80 >> col)) != 0 {
                    let px = x.saturating_add(col.saturating_mul(s));
                    let py = y.saturating_add((row as u32).saturating_mul(s));
                    if s == 1 {
                        self.put_pixel_raw(px, py, fg_encoded);
                    } else {
                        for dy in 0..s {
                            for dx in 0..s {
                                self.put_pixel_raw(
                                    px.saturating_add(dx),
                                    py.saturating_add(dy),
                                    fg_encoded,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn draw_text(&mut self, x: u32, y: u32, text: &str, fg_rgb: u32, scale: u32) {
        let fg = self.encode_rgb(fg_rgb);
        let step = CHAR_W.saturating_mul(scale.max(1));
        let mut cx = x;
        for b in text.bytes() {
            if cx.saturating_add(step) > self.width {
                break;
            }
            self.draw_glyph(cx, y, b, fg, scale);
            cx = cx.saturating_add(step);
        }
    }

    fn draw_text_truncated(&mut self, x: u32, y: u32, max_w: u32, text: &str, fg_rgb: u32) {
        let max_chars = (max_w / CHAR_W) as usize;
        if max_chars == 0 {
            return;
        }
        let bytes = text.as_bytes();
        if bytes.len() <= max_chars {
            self.draw_text(x, y, text, fg_rgb, 1);
        } else if max_chars <= 3 {
            let fg = self.encode_rgb(fg_rgb);
            for i in 0..max_chars {
                self.draw_glyph(x + (i as u32) * CHAR_W, y, b'.', fg, 1);
            }
        } else {
            let fg = self.encode_rgb(fg_rgb);
            let keep = max_chars - 3;
            for (i, &b) in bytes.iter().take(keep).enumerate() {
                self.draw_glyph(x + (i as u32) * CHAR_W, y, b, fg, 1);
            }
            for i in 0..3 {
                self.draw_glyph(x + ((keep + i) as u32) * CHAR_W, y, b'.', fg, 1);
            }
        }
    }

    fn draw_pill(&mut self, x: u32, y: u32, text: &str, bg_rgb: u32, fg_rgb: u32) -> u32 {
        let pad_x = 8u32;
        let pill_w = (text.len() as u32)
            .saturating_mul(CHAR_W)
            .saturating_add(pad_x * 2);
        let pill_h = 22u32;
        self.fill_rect(x, y, pill_w, pill_h, bg_rgb);
        self.draw_text(x + pad_x, y + 3, text, fg_rgb, 1);
        pill_w
    }

    fn draw_checkbox(&mut self, x: u32, y: u32, checked: bool, focused: bool) {
        let sz = 18u32;
        if checked {
            self.fill_rect(x, y, sz, sz, COL_CHECK_ON);
            let fg = self.encode_rgb(COL_TEXT_BRIGHT);
            // Crisp 2px checkmark inside the 18x18 box.
            for i in 0..4u32 {
                self.put_pixel_raw(x + 4 + i, y + 9 + i, fg);
                self.put_pixel_raw(x + 4 + i, y + 10 + i, fg);
            }
            for i in 0..7u32 {
                self.put_pixel_raw(x + 8 + i, y + 12 - i, fg);
                self.put_pixel_raw(x + 8 + i, y + 13 - i, fg);
            }
        } else {
            self.fill_rect(x, y, sz, sz, COL_CHECK_OFF_BG);
            let border = if focused {
                COL_ACCENT_L
            } else {
                COL_CHECK_OFF_BORDER
            };
            self.draw_rect_outline(x, y, sz, sz, border);
        }
    }

    /// Blit the complete backbuffer to the UEFI GOP framebuffer row-by-row.
    fn present(&self) {
        let row_pixels = self.width as usize;
        let stride_bytes = (self.stride as usize).saturating_mul(4);
        let row_bytes = row_pixels.saturating_mul(4);
        for y in 0..(self.height as usize) {
            let dst_off = y.saturating_mul(stride_bytes);
            if dst_off.saturating_add(row_bytes) > self.fb_size {
                break;
            }
            let src_off = y.saturating_mul(row_pixels);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.backbuf.as_ptr().add(src_off) as *const u8,
                    self.fb_base.add(dst_off),
                    row_bytes,
                );
            }
        }
    }

    fn draw_window_frame(&mut self) -> (u32, u32, u32, u32) {
        self.fill_vgradient(0, 0, self.width, self.height, COL_BG_TOP, COL_BG_BOT);

        let margin_x = if self.width >= 960 { 64 } else { 20 };
        let margin_y = if self.height >= 640 { 36 } else { 16 };
        let card_w = self.width.saturating_sub(margin_x * 2).clamp(600, 880);
        let card_h = self.height.saturating_sub(margin_y * 2).clamp(444, 620);
        let card_x = (self.width.saturating_sub(card_w)) / 2;
        let card_y = (self.height.saturating_sub(card_h)) / 2;

        // Drop shadow + window card + top gradient accent bar.
        self.fill_rect(card_x + 8, card_y + 8, card_w, card_h, COL_SHADOW);
        self.fill_rect(card_x, card_y, card_w, card_h, COL_CARD_BG);
        self.draw_rect_outline(card_x, card_y, card_w, card_h, COL_CARD_BORDER);
        self.fill_hgradient(
            card_x + 1,
            card_y + 1,
            card_w - 2,
            4,
            COL_ACCENT_L,
            COL_ACCENT_R,
        );

        // Header bar.
        let hdr_y = card_y + 16;
        self.draw_text(card_x + 24, hdr_y, "NILIX OS", COL_ACCENT_L, 1);
        self.draw_text(
            card_x + 24 + 9 * CHAR_W,
            hdr_y,
            "UEFI Boot Manager",
            COL_TEXT_BRIGHT,
            1,
        );
        let badge = "GNU/glibc 2.41  x86_64";
        let badge_w = (badge.len() as u32) * CHAR_W + 16;
        if card_w > badge_w + 260 {
            self.draw_pill(
                card_x + card_w - badge_w - 24,
                hdr_y.saturating_sub(3),
                badge,
                COL_PILL_BG,
                COL_PILL_FG,
            );
        }
        self.fill_rect(card_x + 1, card_y + 46, card_w - 2, 1, COL_CARD_BORDER);

        (card_x, card_y, card_w, card_h)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_menu(
        &mut self,
        cfg: &BootConfig,
        selected: usize,
        cmdline: &str,
        cmdline_truncated: bool,
        max_cmdline_bytes: usize,
        remaining_secs: Option<u32>,
        mode: MenuMode,
        comp_enabled: &[bool],
        comp_customized: bool,
        comp_cursor: usize,
    ) {
        let (card_x, card_y, card_w, card_h) = self.draw_window_frame();
        let inner_x = card_x + 24;
        let inner_w = card_w.saturating_sub(48);
        let footer_h = 38u32;
        let footer_y = card_y + card_h - footer_h - 1;

        match mode {
            MenuMode::SelectComponents => {
                self.draw_text(
                    inner_x,
                    card_y + 58,
                    "SOFTWARE & PACKAGE SELECTION (GNU/GLIBC 2.41)",
                    COL_ACCENT_L,
                    1,
                );
                self.draw_text(
                    inner_x,
                    card_y + 78,
                    "Select components passed via nilix.pkgs= to nilix-install:",
                    COL_TEXT_MUTED,
                    1,
                );

                let list_top = card_y + 104;
                let summary_h = 44u32;
                let avail_h = footer_y.saturating_sub(list_top + summary_h + 12);
                let n = cfg.components.len().max(1) as u32;
                let row_h = (avail_h / n).clamp(24, 34);
                let max_visible = (avail_h / row_h).max(1) as usize;
                let view_start = if comp_cursor >= max_visible {
                    comp_cursor + 1 - max_visible
                } else {
                    0
                };

                for (slot, (idx, comp)) in cfg
                    .components
                    .iter()
                    .enumerate()
                    .skip(view_start)
                    .take(max_visible)
                    .enumerate()
                {
                    let ry = list_top + (slot as u32) * row_h;
                    let focused = idx == comp_cursor;
                    let checked = comp_enabled.get(idx).copied().unwrap_or(false);
                    let row_bg = if focused {
                        COL_ROW_ACTIVE_BG
                    } else {
                        COL_ROW_BG
                    };
                    self.fill_rect(inner_x, ry, inner_w, row_h.saturating_sub(3), row_bg);
                    if focused {
                        self.fill_rect(
                            inner_x,
                            ry,
                            4,
                            row_h.saturating_sub(3),
                            COL_ROW_ACTIVE_BORDER,
                        );
                    }
                    let box_y = ry + row_h.saturating_sub(21) / 2;
                    self.draw_checkbox(inner_x + 14, box_y, checked, focused);

                    let text_y = ry + row_h.saturating_sub(19) / 2;
                    let id_pill = comp.id.as_str();
                    let pill_w = (id_pill.len() as u32) * CHAR_W + 16;
                    let label_max_w = inner_w.saturating_sub(56 + pill_w + 16);
                    self.draw_text_truncated(
                        inner_x + 44,
                        text_y,
                        label_max_w,
                        &comp.label,
                        if focused {
                            COL_TEXT_BRIGHT
                        } else {
                            COL_TEXT_PRIMARY
                        },
                    );
                    self.draw_pill(
                        inner_x + inner_w - pill_w - 10,
                        ry + row_h.saturating_sub(25) / 2,
                        id_pill,
                        if checked {
                            COL_CHIP_BG
                        } else {
                            COL_PILL_DIM_BG
                        },
                        if checked {
                            COL_CHIP_FG
                        } else {
                            COL_PILL_DIM_FG
                        },
                    );
                }

                // Selected summary bar.
                let sum_y = footer_y.saturating_sub(summary_h + 6);
                self.fill_rect(inner_x, sum_y, inner_w, summary_h - 4, COL_PANEL_BG);
                self.draw_rect_outline(inner_x, sum_y, inner_w, summary_h - 4, COL_PANEL_BORDER);
                let sel_text = format!(
                    "Selected: {}",
                    format_selected_components(cfg, comp_enabled)
                );
                self.draw_text_truncated(
                    inner_x + 12,
                    sum_y + 12,
                    inner_w.saturating_sub(24),
                    &sel_text,
                    COL_PILL_FG,
                );

                // Footer hotkeys.
                self.fill_rect(card_x + 1, footer_y, card_w - 2, footer_h, COL_FOOTER_BG);
                self.fill_rect(card_x + 1, footer_y, card_w - 2, 1, COL_CARD_BORDER);
                self.draw_text_truncated(
                    inner_x,
                    footer_y + 11,
                    inner_w,
                    "[Up/Down] Move   [Space] Toggle   [a] All   [n] None   [Enter] Apply   [Esc] Back",
                    COL_TEXT_MUTED,
                );
            }
            MenuMode::Main | MenuMode::EditCmdline => {
                let mut hdr_y = card_y + 56;
                if let Some(ref warn_msg) = cfg.warning {
                    let banner_h = 24u32;
                    self.fill_rect(
                        inner_x,
                        hdr_y.saturating_sub(2),
                        inner_w,
                        banner_h,
                        COL_AMBER_BG,
                    );
                    self.draw_rect_outline(
                        inner_x,
                        hdr_y.saturating_sub(2),
                        inner_w,
                        banner_h,
                        COL_AMBER_FG,
                    );
                    let banner_text = format!("! {}", warn_msg);
                    self.draw_text_truncated(
                        inner_x + 10,
                        hdr_y + 2,
                        inner_w.saturating_sub(20),
                        &banner_text,
                        COL_AMBER_FG,
                    );
                    hdr_y += banner_h + 6;
                }

                let list_top = hdr_y + 20;
                let details_h = if mode == MenuMode::EditCmdline {
                    124u32
                } else {
                    118u32
                };
                let countdown_h = 28u32;
                let avail_list_h = footer_y.saturating_sub(list_top + details_h + countdown_h + 18);
                let entry_count = cfg.entries.len().max(1) as u32;
                let row_h = (avail_list_h / entry_count).clamp(24, 34);
                let max_visible = (avail_list_h / row_h).max(1) as usize;
                let view_start = if selected >= max_visible {
                    selected + 1 - max_visible
                } else {
                    0
                };
                let view_end = (view_start + max_visible).min(cfg.entries.len());
                let scrollable = cfg.entries.len() > max_visible;

                self.draw_text(inner_x, hdr_y, "BOOT ENTRIES", COL_TEXT_DIM, 1);
                if scrollable {
                    let range_text = format!(
                        "Showing {}-{} of {}  (Up/Down/PgUp/PgDn)",
                        view_start + 1,
                        view_end,
                        cfg.entries.len()
                    );
                    let rw = (range_text.len() as u32) * CHAR_W;
                    if inner_w > rw + 120 {
                        self.draw_text(
                            inner_x + inner_w - rw,
                            hdr_y,
                            &range_text,
                            COL_TEXT_MUTED,
                            1,
                        );
                    }
                }

                let row_w = if scrollable {
                    inner_w.saturating_sub(12)
                } else {
                    inner_w
                };

                for (slot, (idx, entry)) in cfg
                    .entries
                    .iter()
                    .enumerate()
                    .skip(view_start)
                    .take(max_visible)
                    .enumerate()
                {
                    let ry = list_top + (slot as u32) * row_h;
                    let active = idx == selected;
                    let row_bg = if active {
                        COL_ROW_ACTIVE_BG
                    } else {
                        COL_ROW_BG
                    };
                    self.fill_rect(inner_x, ry, row_w, row_h.saturating_sub(3), row_bg);
                    if active {
                        self.fill_rect(
                            inner_x,
                            ry,
                            4,
                            row_h.saturating_sub(3),
                            COL_ROW_ACTIVE_BORDER,
                        );
                    }
                    let num_tag = format!("{}", idx + 1);
                    let pill_y = ry + row_h.saturating_sub(25) / 2;
                    let tag_w = self.draw_pill(
                        inner_x + 12,
                        pill_y,
                        &num_tag,
                        if active {
                            COL_ACCENT_L
                        } else {
                            COL_PILL_DIM_BG
                        },
                        if active { COL_BG_TOP } else { COL_PILL_DIM_FG },
                    );
                    let text_y = ry + row_h.saturating_sub(19) / 2;
                    let badge_spec: Option<(alloc::string::String, u32, u32)> =
                        if entry.fs_handle.is_some() {
                            Some((
                                alloc::string::String::from("LOCAL DISK"),
                                COL_INSTALLED_BG,
                                COL_INSTALLED_FG,
                            ))
                        } else {
                            match entry.role {
                                BootRole::KnownGood => Some((
                                    alloc::string::String::from("KNOWN GOOD"),
                                    COL_INSTALLED_BG,
                                    COL_INSTALLED_FG,
                                )),
                                BootRole::Staged => {
                                    let label = match entry.effective_tries {
                                        Some(t) => format!("TESTING ({})", t),
                                        None => alloc::string::String::from("TESTING"),
                                    };
                                    Some((label, COL_AMBER_BG, COL_AMBER_FG))
                                }
                                BootRole::Recovery => Some((
                                    alloc::string::String::from("RECOVERY"),
                                    COL_AMBER_BG,
                                    COL_AMBER_FG,
                                )),
                                BootRole::Previous => Some((
                                    alloc::string::String::from("PREVIOUS"),
                                    COL_PILL_DIM_BG,
                                    COL_PILL_DIM_FG,
                                )),
                                _ => None,
                            }
                        };
                    let badge_reserve = if let Some((badge, bg, fg)) = badge_spec {
                        let bw = (badge.len() as u32) * CHAR_W + 16;
                        self.draw_pill(inner_x + row_w - bw - 10, pill_y, &badge, bg, fg);
                        bw + 20
                    } else {
                        0
                    };
                    self.draw_text_truncated(
                        inner_x + 12 + tag_w + 12,
                        text_y,
                        row_w.saturating_sub(tag_w + 36 + badge_reserve),
                        &entry.title,
                        if active {
                            COL_TEXT_BRIGHT
                        } else {
                            COL_TEXT_PRIMARY
                        },
                    );
                }

                // Draw vertical scrollbar track + thumb when list exceeds viewport.
                if scrollable {
                    let track_x = inner_x + inner_w - 6;
                    let track_h = (max_visible as u32).saturating_mul(row_h).saturating_sub(3);
                    if track_h > 8 {
                        self.fill_rect(track_x, list_top, 4, track_h, COL_BAR_TRACK);
                        let total = cfg.entries.len() as u32;
                        let thumb_h = track_h
                            .saturating_mul(max_visible as u32)
                            .saturating_div(total)
                            .clamp(16, track_h);
                        let max_scroll =
                            cfg.entries.len().saturating_sub(max_visible).max(1) as u32;
                        let thumb_y = list_top
                            + track_h
                                .saturating_sub(thumb_h)
                                .saturating_mul(view_start as u32)
                                .saturating_div(max_scroll);
                        self.fill_rect(track_x, thumb_y, 4, thumb_h, COL_ACCENT_L);
                    }
                }

                // Details / Edit box.
                let det_y = footer_y.saturating_sub(details_h + countdown_h + 10);
                self.fill_rect(inner_x, det_y, inner_w, details_h, COL_PANEL_BG);
                let det_border = if mode == MenuMode::EditCmdline {
                    COL_ACCENT_L
                } else {
                    COL_PANEL_BORDER
                };
                self.draw_rect_outline(inner_x, det_y, inner_w, details_h, det_border);

                let entry = &cfg.entries[selected];
                let source_suffix = if entry.fs_handle.is_some() {
                    "   |   Source: Local Disk ESP"
                } else {
                    ""
                };
                let kern_line = if let Some(ref initrd) = entry.initramfs {
                    format!(
                        "Kernel: \\{}   |   Initramfs: \\{}{}",
                        entry.kernel, initrd, source_suffix
                    )
                } else {
                    format!("Kernel: \\{}{}", entry.kernel, source_suffix)
                };
                self.draw_text_truncated(
                    inner_x + 12,
                    det_y + 10,
                    inner_w.saturating_sub(24),
                    &kern_line,
                    COL_TEXT_MUTED,
                );

                // Packages row.
                let pkg_y = det_y + 34;
                self.draw_text(inner_x + 12, pkg_y + 2, "Packages:", COL_TEXT_DIM, 1);
                if cfg.components.is_empty() {
                    self.draw_text(
                        inner_x + 12 + 10 * CHAR_W,
                        pkg_y + 2,
                        "(none configured)",
                        COL_TEXT_DIM,
                        1,
                    );
                } else if !comp_customized {
                    self.draw_text_truncated(
                        inner_x + 12 + 10 * CHAR_W,
                        pkg_y + 2,
                        inner_w.saturating_sub(24 + 10 * CHAR_W),
                        "Profile defaults (press 'c' to customize)",
                        COL_TEXT_MUTED,
                    );
                } else {
                    let mut chip_x = inner_x + 12 + 10 * CHAR_W;
                    let right_lim = inner_x + inner_w - 12;
                    let ellipsis_reserve = 3 * CHAR_W;
                    let mut any = false;
                    for (comp, &on) in cfg.components.iter().zip(comp_enabled.iter()) {
                        if !on {
                            continue;
                        }
                        any = true;
                        let need_w = (comp.id.len() as u32) * CHAR_W + 16;
                        if chip_x.saturating_add(need_w)
                            > right_lim.saturating_sub(ellipsis_reserve)
                        {
                            if chip_x.saturating_add(ellipsis_reserve) <= right_lim {
                                self.draw_text(chip_x, pkg_y + 2, "...", COL_CHIP_FG, 1);
                            }
                            break;
                        }
                        let w = self.draw_pill(
                            chip_x,
                            pkg_y.saturating_sub(1),
                            &comp.id,
                            COL_CHIP_BG,
                            COL_CHIP_FG,
                        );
                        chip_x += w + 6;
                    }
                    if !any {
                        self.draw_pill(
                            chip_x,
                            pkg_y.saturating_sub(1),
                            "none",
                            COL_PILL_DIM_BG,
                            COL_PILL_DIM_FG,
                        );
                    }
                }

                // Cmdline row (or interactive edit box).
                let cmd_y = det_y + 66;
                if mode == MenuMode::EditCmdline {
                    let over_limit = cmdline.len() > max_cmdline_bytes;
                    let hdr = format!(
                        "EDIT CMDLINE ({}/{} bytes):",
                        cmdline.len(),
                        max_cmdline_bytes
                    );
                    let hdr_col = if over_limit {
                        COL_AMBER_FG
                    } else {
                        COL_ACCENT_L
                    };
                    self.draw_text(inner_x + 12, cmd_y, &hdr, hdr_col, 1);
                    let input_y = cmd_y + 20;
                    self.fill_rect(inner_x + 12, input_y, inner_w - 24, 26, COL_BG_TOP);
                    self.draw_rect_outline(inner_x + 12, input_y, inner_w - 24, 26, hdr_col);
                    let max_vis = ((inner_w.saturating_sub(44)) / CHAR_W) as usize;
                    let vis_str = if cmdline.len() > max_vis.saturating_sub(1) {
                        let mut start = cmdline.len().saturating_sub(max_vis.saturating_sub(1));
                        while start < cmdline.len() && !cmdline.is_char_boundary(start) {
                            start += 1;
                        }
                        &cmdline[start..]
                    } else {
                        cmdline
                    };
                    self.draw_text(inner_x + 18, input_y + 5, vis_str, COL_TEXT_BRIGHT, 1);
                    let cur_x = inner_x + 18 + (vis_str.chars().count() as u32) * CHAR_W;
                    self.fill_rect(cur_x, input_y + 4, 8, 18, hdr_col);
                } else {
                    self.draw_text(inner_x + 12, cmd_y, "Cmdline:", COL_TEXT_DIM, 1);
                    self.draw_text_truncated(
                        inner_x + 12,
                        cmd_y + 20,
                        inner_w.saturating_sub(24),
                        cmdline,
                        if cmdline_truncated {
                            COL_AMBER_FG
                        } else {
                            COL_TEXT_PRIMARY
                        },
                    );
                }

                // Countdown / status strip.
                let status_y = det_y + details_h + 6;
                if mode == MenuMode::EditCmdline {
                    self.draw_text(
                        inner_x,
                        status_y + 4,
                        "Editing kernel command line - Enter to save, Esc to discard.",
                        COL_ACCENT_L,
                        1,
                    );
                } else if cmdline_truncated {
                    let msg = format!(
                        "! ERROR: Cmdline exceeds {}B limit (press 'e' to shorten before booting)",
                        max_cmdline_bytes
                    );
                    self.draw_text_truncated(inner_x, status_y + 4, inner_w, &msg, COL_AMBER_FG);
                } else if let Some(secs) = remaining_secs {
                    let msg = format!("Auto-booting in {}s...", secs);
                    self.draw_text(inner_x, status_y + 4, &msg, COL_TEXT_MUTED, 1);
                    let bar_x = inner_x + 210;
                    let bar_w = inner_w.saturating_sub(210);
                    if bar_w > 40 {
                        let bar_y = status_y + 8;
                        self.fill_rect(bar_x, bar_y, bar_w, 8, COL_BAR_TRACK);
                        let denom = cfg.timeout_secs.max(1);
                        let fill_w = bar_w.saturating_mul(secs.min(denom)) / denom;
                        self.fill_rect(bar_x, bar_y, fill_w, 8, COL_BAR_FILL);
                    }
                } else {
                    let pw =
                        self.draw_pill(inner_x, status_y, "PAUSED", COL_AMBER_BG, COL_AMBER_FG);
                    self.draw_text_truncated(
                        inner_x + pw + 12,
                        status_y + 3,
                        inner_w.saturating_sub(pw + 12),
                        "Auto-boot paused - select entry or press Enter to boot.",
                        COL_TEXT_MUTED,
                    );
                }

                // Footer hotkeys.
                self.fill_rect(card_x + 1, footer_y, card_w - 2, footer_h, COL_FOOTER_BG);
                self.fill_rect(card_x + 1, footer_y, card_w - 2, 1, COL_CARD_BORDER);
                let max_digit = cfg.entries.len().min(9);
                let rb_hint = if cfg.known_good_index.is_some() {
                    "   [r] Known-Good"
                } else {
                    ""
                };
                let footer_text = if mode == MenuMode::EditCmdline {
                    alloc::string::String::from(
                        "Type ASCII   [Backspace] Delete   [Enter] Save   [Esc] Cancel",
                    )
                } else if cfg.components.is_empty() {
                    format!(
                        "[Up/Down / 1-{}] Select   [Enter] Boot   [e] Edit{}   [Space] Pause",
                        max_digit, rb_hint
                    )
                } else {
                    format!(
                        "[Up/Down / 1-{}] Select   [Enter] Boot   [c] Pkgs   [e] Edit{}   [Space] Pause",
                        max_digit, rb_hint
                    )
                };
                self.draw_text_truncated(
                    inner_x,
                    footer_y + 11,
                    inner_w,
                    &footer_text,
                    COL_TEXT_MUTED,
                );
            }
        }

        self.present();
    }

    pub fn render_booting(&mut self, title: &str, cmdline: &str) {
        let (card_x, card_y, card_w, card_h) = self.draw_window_frame();
        let inner_x = card_x + 24;
        let inner_w = card_w.saturating_sub(48);
        let mid_y = card_y + card_h / 2 - 40;

        self.draw_text(inner_x, mid_y, "Booting Nilix OS...", COL_ACCENT_L, 2);
        self.draw_text_truncated(inner_x, mid_y + 44, inner_w, title, COL_TEXT_BRIGHT);
        self.draw_text_truncated(inner_x, mid_y + 72, inner_w, cmdline, COL_TEXT_MUTED);
        self.fill_hgradient(inner_x, mid_y + 104, inner_w, 6, COL_ACCENT_L, COL_ACCENT_R);
        self.present();
    }
}
