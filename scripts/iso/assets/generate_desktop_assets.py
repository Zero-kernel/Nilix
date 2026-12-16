#!/usr/bin/env python3
"""Deterministic pure-Python PNG generator for Nilix OS Desktop wallpaper
(1280x800 Fedora/GNOME-inspired dark aurora) and crisp 24x24 top-bar icons.

Zero third-party dependencies (stdlib `math`, `struct`, `zlib` only) so CI and
local release builds produce bit-identical desktop artwork.
"""
from __future__ import annotations

import math
from pathlib import Path
import struct
import zlib


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFF_FFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_rgba_png(path: Path, width: int, height: int, rows: list[bytes]) -> None:
    raw = b"".join(b"\x00" + r for r in rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def generate_aurora_wallpaper(path: Path, width: int = 1280, height: int = 800) -> None:
    """Generate a smooth 1280x800 Fedora/GNOME-inspired deep midnight aurora PNG."""
    rows: list[bytes] = []
    inv_w = 1.0 / width
    inv_h = 1.0 / height
    for y in range(height):
        ny = y * inv_h
        row = bytearray(width * 4)
        # Base vertical midnight slate-to-indigo gradient
        base_r = 10.0 + 10.0 * ny
        base_g = 15.0 + 18.0 * (1.0 - abs(ny - 0.45))
        base_b = 30.0 + 36.0 * (1.0 - abs(ny - 0.35))
        for x in range(width):
            nx = x * inv_w
            # Two overlapping smooth aurora ribbons (sky blue & violet-teal)
            w1 = 0.42 + 0.14 * math.sin(nx * 4.2 + 0.6) + 0.05 * math.cos(nx * 8.5)
            d1 = abs(ny - w1)
            glow1 = math.exp(-(d1 * d1) / 0.018)

            w2 = 0.60 + 0.12 * math.cos(nx * 3.4 - 0.8)
            d2 = abs(ny - w2)
            glow2 = math.exp(-(d2 * d2) / 0.025)

            # Soft radial highlight top-right
            dx = nx - 0.78
            dy = ny - 0.24
            rad = math.exp(-(dx * dx + dy * dy) / 0.14)

            r = min(255, int(base_r + 18.0 * glow1 + 52.0 * glow2 + 24.0 * rad))
            g = min(255, int(base_g + 105.0 * glow1 + 36.0 * glow2 + 65.0 * rad))
            b = min(255, int(base_b + 165.0 * glow1 + 120.0 * glow2 + 125.0 * rad))
            off = x * 4
            row[off] = r
            row[off + 1] = g
            row[off + 2] = b
            row[off + 3] = 255
        rows.append(bytes(row))
    write_rgba_png(path, width, height, rows)


def _draw_icon(
    path: Path,
    bg: tuple[int, int, int],
    border: tuple[int, int, int],
    glyph_rows: list[str],
    fg: tuple[int, int, int] = (248, 250, 252),
) -> None:
    size = 24
    rows: list[bytes] = []
    for y in range(size):
        row = bytearray(size * 4)
        for x in range(size):
            # Rounded 24x24 badge with 3px corner radius
            corner = (x < 3 or x >= size - 3) and (y < 3 or y >= size - 3)
            if corner and ((x in (0, size - 1) and y in (0, 1, size - 2, size - 1)) or (y in (0, size - 1) and x in (1, size - 2))):
                continue
            is_border = x == 0 or y == 0 or x == size - 1 or y == size - 1
            r, g, b = border if is_border else bg
            # Center 12x12 glyph at (6..18, 6..18)
            gx = x - 6
            gy = y - 6
            if 0 <= gy < len(glyph_rows) and 0 <= gx < len(glyph_rows[gy]):
                if glyph_rows[gy][gx] == "#":
                    r, g, b = fg
            off = x * 4
            row[off] = r
            row[off + 1] = g
            row[off + 2] = b
            row[off + 3] = 255
        rows.append(bytes(row))
    write_rgba_png(path, size, size, rows)


def generate_panel_icons(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Install Nilix OS (sky blue download/disk arrow)
    _draw_icon(
        out_dir / "install.png",
        (2, 132, 199),
        (56, 189, 248),
        [
            ".....##.....",
            ".....##.....",
            ".....##.....",
            ".....##.....",
            "..########..",
            "...######...",
            "....####....",
            ".....##.....",
            "............",
            ".##########.",
            ".#........#.",
            ".##########.",
        ],
    )
    # 2. System Rescue (emerald medical/repair cross)
    _draw_icon(
        out_dir / "rescue.png",
        (22, 163, 74),
        (74, 222, 128),
        [
            "....####....",
            "....####....",
            "....####....",
            "....####....",
            "############",
            "############",
            "############",
            "############",
            "....####....",
            "....####....",
            "....####....",
            "....####....",
        ],
    )
    # 3. Files (amber folder)
    _draw_icon(
        out_dir / "files.png",
        (217, 119, 6),
        (251, 191, 36),
        [
            ".#####......",
            ".######.....",
            ".##########.",
            ".#........#.",
            ".#........#.",
            ".#........#.",
            ".#........#.",
            ".#........#.",
            ".#........#.",
            ".##########.",
            "............",
            "............",
        ],
    )
    # 4. Firefox Browser (orange-indigo globe)
    _draw_icon(
        out_dir / "browser.png",
        (234, 88, 12),
        (251, 146, 60),
        [
            "...######...",
            ".##..##..##.",
            ".#...##...#.",
            "#....##....#",
            "############",
            "#....##....#",
            "#....##....#",
            "############",
            "#....##....#",
            ".#...##...#.",
            ".##..##..##.",
            "...######...",
        ],
    )
    # 5. Text Editor (violet document)
    _draw_icon(
        out_dir / "editor.png",
        (124, 58, 237),
        (167, 139, 250),
        [
            ".########...",
            ".#......##..",
            ".#.......##.",
            ".#.#####..#.",
            ".#........#.",
            ".#.######.#.",
            ".#........#.",
            ".#.######.#.",
            ".#........#.",
            ".#.####...#.",
            ".#........#.",
            ".##########.",
        ],
    )
    # 6. System Monitor (cyan pulse wave)
    _draw_icon(
        out_dir / "monitor.png",
        (14, 116, 144),
        (34, 211, 238),
        [
            "............",
            "......#.....",
            "......#.....",
            ".....#.#....",
            ".....#.#....",
            "....#...#...",
            "####....#.##",
            ".........##.",
            "............",
            "............",
            "............",
            "............",
        ],
    )
    # 7. Terminal (slate >_)
    _draw_icon(
        out_dir / "terminal.png",
        (30, 41, 59),
        (100, 116, 139),
        [
            "............",
            ".##.........",
            "..##........",
            "...##.......",
            "....##......",
            "...##.......",
            "..##........",
            ".##.........",
            "......#####.",
            "......#####.",
            "............",
            "............",
        ],
    )


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/nilix-desktop-assets")
    generate_aurora_wallpaper(out / "nilix-aurora.png")
    generate_panel_icons(out / "icons")
    print(f"Generated desktop assets in {out}")
