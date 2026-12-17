"""Generate the Model Workshop circular badge v4 (PREVIEW ONLY - not wired).

v3's flaw: the name was squeezed into leftover space and unreadable at icon
sizes. v4 flips the hierarchy - the bow becomes a compact emblem at the top
and "MODEL / WORKSHOP" becomes the hero: two large lines (Segoe UI Black
where available, else Bold) filling the disc's lower two-thirds, in the
silver/azure shimmer. Same cog ring, navy disc, silver trim, shrink arrows.
Preview PNG and .ico are produced; wiring waits for approval.
"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

VB = 48.0
MASTER = 1024
S = MASTER / VB

SILVER = (200, 206, 216, 255)     # #c8ced6 - steel
SILVER_HI = (232, 236, 242, 255)  # #e8ecf2 - bright steel (shimmer mid)
BLUE_BG = (11, 28, 62, 255)       # #0b1c3e - deep navy disc
BLUE_ACC = (77, 163, 255, 255)    # #4da3ff - azure bow fill / shimmer ends

N_TEETH = 10
R_OUT = 23.0
R_ROOT = 19.8
R_DISC = 17.6

BOW_SCALE = 0.35    # compact emblem at top
BOW_CY = 12.9
STROKE = 2.0
KNOT_R = 5.0
ARROW_TIP = 9.6
ARROW_BASE = 12.0
ARROW_HH = 1.8

TEXT_LINES = ["MODEL", "WORKSHOP"]
TEXT_CY = [23.2, 31.7]
TEXT_MAX_W = 31.0            # viewBox units; widest-line budget (chord)
FONT_CANDIDATES = ["C:/Windows/Fonts/segouibl.ttf",    # Segoe UI Black
                   "C:/Windows/Fonts/segoeuib.ttf",    # Segoe UI Bold
                   "C:/Windows/Fonts/arialbd.ttf"]

# Bow loops from the favicon SVG, as cubic beziers (viewBox 0 0 48 48).
LOOP_L = [((24, 24), (14, 8), (3, 10), (4, 22)),
          ((4, 22), (5, 34), (16, 32), (24, 24))]
LOOP_R = [((24, 24), (34, 8), (45, 10), (44, 22)),
          ((44, 22), (43, 34), (32, 32), (24, 24))]


def sc(x, y):
    return (x * S, y * S)


def bow_pt(x, y):
    return (24 + (x - 24) * BOW_SCALE, BOW_CY + (y - 24) * BOW_SCALE)


def cubic(p0, p1, p2, p3, t):
    mt = 1.0 - t
    x = (mt ** 3 * p0[0] + 3 * mt * mt * t * p1[0]
         + 3 * mt * t * t * p2[0] + t ** 3 * p3[0])
    y = (mt ** 3 * p0[1] + 3 * mt * mt * t * p1[1]
         + 3 * mt * t * t * p2[1] + t ** 3 * p3[1])
    return bow_pt(x, y)


def sample_loop(segs, n=300):
    pts = []
    for (p0, p1, p2, p3) in segs:
        for i in range(n + 1):
            pts.append(cubic(p0, p1, p2, p3, i / n))
    return pts


def gear_polygon():
    pts = []
    step = 2 * math.pi / N_TEETH
    tooth = step * 0.5
    for i in range(N_TEETH):
        a0 = i * step - tooth / 2
        a1 = i * step + tooth / 2
        va0 = a0 - (step - tooth) / 2
        for k in range(7):
            a = va0 + (a0 - va0) * k / 6
            pts.append((24 + R_ROOT * math.cos(a), 24 + R_ROOT * math.sin(a)))
        pts.append((24 + R_OUT * math.cos(a0), 24 + R_OUT * math.sin(a0)))
        for k in range(1, 7):
            a = a0 + (a1 - a0) * k / 6
            pts.append((24 + R_OUT * math.cos(a), 24 + R_OUT * math.sin(a)))
        pts.append((24 + R_ROOT * math.cos(a1), 24 + R_ROOT * math.sin(a1)))
    return pts


def pick_font():
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    raise SystemExit("no usable font found")


def gradient_colors(w):
    """azure -> silver -> azure shimmer across the width."""
    cols = []
    for x in range(w):
        t = x / max(1, w - 1)
        if t < 0.5:
            u = t / 0.5
            rgb = tuple(int(BLUE_ACC[i] + (SILVER_HI[i] - BLUE_ACC[i]) * u) for i in range(3))
        else:
            u = (t - 0.5) / 0.5
            rgb = tuple(int(SILVER_HI[i] + (BLUE_ACC[i] - SILVER_HI[i]) * u) for i in range(3))
        cols.append(rgb + (255,))
    return cols


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    img = Image.new("RGBA", (MASTER, MASTER), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # silver cog ring + navy disc
    d.polygon([sc(x, y) for (x, y) in gear_polygon()], fill=SILVER)
    d.ellipse([sc(24 - R_DISC, 24 - R_DISC), sc(24 + R_DISC, 24 + R_DISC)], fill=BLUE_BG)

    # bow emblem: azure fill, silver outline, silver knot
    w = max(1, int(round(STROKE * S * BOW_SCALE)))
    for segs in (LOOP_L, LOOP_R):
        pts = [sc(x, y) for (x, y) in sample_loop(segs)]
        d.polygon(pts, fill=BLUE_ACC)
        for a, b in zip(pts, pts[1:]):
            d.line([a, b], fill=SILVER, width=w)
    kr = KNOT_R * BOW_SCALE
    d.ellipse([sc(24 - kr, BOW_CY - kr), sc(24 + kr, BOW_CY + kr)], fill=SILVER)

    # shrink arrows flanking the emblem
    d.polygon([sc(24 - ARROW_BASE, BOW_CY - ARROW_HH),
               sc(24 - ARROW_BASE, BOW_CY + ARROW_HH),
               sc(24 - ARROW_TIP, BOW_CY)], fill=SILVER)
    d.polygon([sc(24 + ARROW_BASE, BOW_CY - ARROW_HH),
               sc(24 + ARROW_BASE, BOW_CY + ARROW_HH),
               sc(24 + ARROW_TIP, BOW_CY)], fill=SILVER)

    # the hero: big two-line name in shimmer
    font_path = pick_font()
    probe = ImageFont.truetype(font_path, 200)
    widest = max(probe.getlength(t) for t in TEXT_LINES)
    size_px = int(200 * (TEXT_MAX_W * S) / widest)
    font = ImageFont.truetype(font_path, size_px)
    for text, cy in zip(TEXT_LINES, TEXT_CY):
        x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
        tw, th = x1 - x0, y1 - y0
        mask = Image.new("L", (tw + 2, th + 2), 0)
        ImageDraw.Draw(mask).text((-x0 + 1, -y0 + 1), text, font=font, fill=255)
        grad = Image.new("RGBA", mask.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(grad)
        cols = gradient_colors(mask.size[0])
        for x in range(mask.size[0]):
            gd.line([(x, 0), (x, mask.size[1])], fill=cols[x])
        px = int(sc(24, cy)[0] - mask.size[0] / 2)
        py = int(sc(24, cy)[1] - mask.size[1] / 2)
        img.paste(grad, (px, py), mask)

    ico = os.path.join(here, "badge_v4.ico")
    img.save(ico, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("wrote:", ico)
    prev = os.path.join(here, "badge_v4-preview.png")
    img.resize((256, 256), Image.LANCZOS).save(prev)
    print("wrote:", prev)


if __name__ == "__main__":
    main()