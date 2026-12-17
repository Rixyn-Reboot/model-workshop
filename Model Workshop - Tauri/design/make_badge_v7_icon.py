"""Generate the Model Workshop badge v7 (PREVIEW ONLY - not wired).

Owner feedback on v6: no hexagon (circle please), no dark blue, no
indigo/amber. v7 returns to the app's own Midnight Glam brand in circle
form: deep plum disc (the program's real background), hot-pink bow at its
approved size, silver cog ring and trim, pink shrink chevrons, and the big
readable "MW" in a pink -> sparkle shimmer. Preview PNG and .ico produced;
wiring waits for approval.
"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

VB = 48.0
MASTER = 1024
S = MASTER / VB

SILVER = (200, 206, 216, 255)     # #c8ced6 - steel cog ring
PLUM_BG = (23, 9, 32, 255)        # #170920 - Midnight Glam deep plum disc
PINK = (255, 79, 178, 255)        # #ff4fb2 - app accent (the bow)
PINK_HI = (255, 147, 210, 255)    # #ff93d2 - accent-2 (trim, chevrons)
SPARK = (255, 217, 240, 255)      # #ffd9f0 - shimmer mid for the MW

N_TEETH = 10
R_OUT = 23.0
R_ROOT = 19.8
R_DISC = 17.6

BOW_SCALE = 0.52    # approved bow size, unchanged
BOW_CY = 19.0
STROKE = 2.0
KNOT_R = 5.0
ARROW_TIP = 12.0
ARROW_BASE = 14.6
ARROW_HH = 2.2

TEXT = "MW"
TEXT_CY = 32.0
TEXT_MAX_W = 20.0
FONT_CANDIDATES = ["C:/Windows/Fonts/segouibl.ttf",
                   "C:/Windows/Fonts/segoeuib.ttf",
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
    """pink -> sparkle -> pink shimmer across the width."""
    cols = []
    for x in range(w):
        t = x / max(1, w - 1)
        if t < 0.5:
            u = t / 0.5
            rgb = tuple(int(PINK[i] + (SPARK[i] - PINK[i]) * u) for i in range(3))
        else:
            u = (t - 0.5) / 0.5
            rgb = tuple(int(SPARK[i] + (PINK[i] - SPARK[i]) * u) for i in range(3))
        cols.append(rgb + (255,))
    return cols


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    img = Image.new("RGBA", (MASTER, MASTER), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # silver cog ring + plum disc
    d.polygon([sc(x, y) for (x, y) in gear_polygon()], fill=SILVER)
    d.ellipse([sc(24 - R_DISC, 24 - R_DISC), sc(24 + R_DISC, 24 + R_DISC)], fill=PLUM_BG)

    # bow at approved size: pink fill, bright pink outline, pink knot
    w = max(1, int(round(STROKE * S * BOW_SCALE)))
    for segs in (LOOP_L, LOOP_R):
        pts = [sc(x, y) for (x, y) in sample_loop(segs)]
        d.polygon(pts, fill=PINK)
        for a, b in zip(pts, pts[1:]):
            d.line([a, b], fill=PINK_HI, width=w)
    kr = KNOT_R * BOW_SCALE
    d.ellipse([sc(24 - kr, BOW_CY - kr), sc(24 + kr, BOW_CY + kr)], fill=PINK_HI)

    # shrink chevrons flanking the bow
    d.polygon([sc(24 - ARROW_BASE, BOW_CY - ARROW_HH),
               sc(24 - ARROW_BASE, BOW_CY + ARROW_HH),
               sc(24 - ARROW_TIP, BOW_CY)], fill=PINK_HI)
    d.polygon([sc(24 + ARROW_BASE, BOW_CY - ARROW_HH),
               sc(24 + ARROW_BASE, BOW_CY + ARROW_HH),
               sc(24 + ARROW_TIP, BOW_CY)], fill=PINK_HI)

    # the big readable MW in shimmer
    font_path = pick_font()
    probe = ImageFont.truetype(font_path, 200)
    w200 = probe.getlength(TEXT)
    size_px = int(200 * (TEXT_MAX_W * S) / w200)
    font = ImageFont.truetype(font_path, size_px)
    x0, y0, x1, y1 = d.textbbox((0, 0), TEXT, font=font)
    tw, th = x1 - x0, y1 - y0
    mask = Image.new("L", (tw + 2, th + 2), 0)
    ImageDraw.Draw(mask).text((-x0 + 1, -y0 + 1), TEXT, font=font, fill=255)
    grad = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    cols = gradient_colors(mask.size[0])
    for x in range(mask.size[0]):
        gd.line([(x, 0), (x, mask.size[1])], fill=cols[x])
    img.paste(grad, (int(sc(24, TEXT_CY)[0] - mask.size[0] / 2),
                     int(sc(24, TEXT_CY)[1] - mask.size[1] / 2)), mask)

    ico = os.path.join(here, "badge_v7.ico")
    img.save(ico, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("wrote:", ico)
    prev = os.path.join(here, "badge_v7-preview.png")
    img.resize((256, 256), Image.LANCZOS).save(prev)
    print("wrote:", prev)


if __name__ == "__main__":
    main()