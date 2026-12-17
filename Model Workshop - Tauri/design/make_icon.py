"""Generate the Model Workshop - Tauri icon source (1024x1024).

Brand: the app's four-point sparkle on the Midnight Glam dark background.
Uses Pillow when available; otherwise a pure-Python scanline fallback
(no external dependencies at all).
"""
import math
import os
import sys

W = H = 1024
CX = CY = 512.0
R_OUT = 380.0   # outer point radius (N/E/S/W)
R_IN = 148.0    # inner radius (diagonals)
BG = (20, 18, 31)      # #14121f - Midnight Glam deep background
STAR = (232, 179, 75)  # warm gold sparkle


def star_points():
    pts = []
    for i in range(8):
        ang = math.radians(-90.0 + i * 45.0)
        rad = R_OUT if i % 2 == 0 else R_IN
        pts.append((CX + rad * math.cos(ang), CY + rad * math.sin(ang)))
    return pts


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon-source.png")
    pts = star_points()
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.polygon(pts, fill=STAR)
        img.save(out)
        print("icon written via Pillow:", out)
        return
    except ImportError:
        pass

    # ---- pure-Python fallback: scanline even-odd fill + zlib PNG ----
    import struct
    import zlib

    rows = []
    bg_row = bytes(BG) * W
    star_row = bytes(STAR)
    for y in range(H):
        xs = []
        for i in range(8):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % 8]
            if (y1 <= y < y2) or (y2 <= y < y1):
                xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        xs.sort()
        row = bytearray(bg_row)
        for k in range(0, len(xs) - 1, 2):
            xa = max(0, int(math.ceil(xs[k])))
            xb = min(W - 1, int(math.floor(xs[k + 1])))
            if xb >= xa:
                row[3 * xa:3 * xb + 3] = star_row * (xb - xa + 1)
        rows.append(bytes(row))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + r for r in rows)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    with open(out, "wb") as f:
        f.write(png)
    print("icon written via pure-Python fallback:", out)


if __name__ == "__main__":
    main()