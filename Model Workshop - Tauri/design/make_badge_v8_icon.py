"""Generate the Model Workshop badge v8 (PREVIEW ONLY - not wired).

Owner palette request: blue and white, with a nice gold accent. v8 =
white cog ring (the workshop machinery, kept neutral), a rich mid-blue
gradient disc (not the dark navy they rejected), the bow in clean white
at its approved size, white MW, and gold used strictly as accent: knot,
shrink chevrons, and a thin rim line between ring and disc.
Blue/white base, gold accent - a true complementary pair. Preview PNG
and .ico produced; wiring waits for approval.
"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

VB = 48.0
MASTER = 1024
S = MASTER / VB

GOLD = (222, 181, 84, 255)       # #deb554 - nice gold (ring, knot, chevrons)
GOLD_HI = (247, 226, 158, 255)   # #f7e29e - gold highlight
BLUE_TOP = (47, 128, 216, 255)   # #2f80d8 - lit blue disc top
BLUE_BOT = (23, 88, 158, 255)    # #17589e - shaded blue disc bottom
WHITE = (247, 250, 253, 255)     # #f7fafd - bow and MW
ICE = (214, 230, 246, 255)       # #d6e6f6 - subtle bow edge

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


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    img = Image.new("RGBA", (MASTER, MASTER), (0, 0, 0, 0))

    # white cog ring (neutral machinery; gold stays an accent)
    d0 = ImageDraw.Draw(img)
    d0.polygon([sc(x, y) for (x, y) in gear_polygon()], fill=WHITE)

    # blue disc with a soft vertical gradient (machined, not flat)
    grad = Image.new("RGBA", (MASTER, MASTER), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for y in range(MASTER):
        t = y / (MASTER - 1)
        c = tuple(int(BLUE_TOP[i] + (BLUE_BOT[i] - BLUE_TOP[i]) * t)
                  for i in range(3)) + (255,)
        gd.line([(0, y), (MASTER, y)], fill=c)
    disc_mask = Image.new("L", (MASTER, MASTER), 0)
    ImageDraw.Draw(disc_mask).ellipse(
        [sc(24 - R_DISC, 24 - R_DISC), sc(24 + R_DISC, 24 + R_DISC)], fill=255)
    img.paste(grad, (0, 0), disc_mask)

    d = ImageDraw.Draw(img)

    # thin gold accent rim between the white ring and the blue disc
    d.ellipse([sc(24 - 18.7, 24 - 18.7), sc(24 + 18.7, 24 + 18.7)],
              outline=GOLD, width=max(1, int(round(0.55 * S))))

    # bow at approved size: white fill, ice edge, gold knot
    w = max(1, int(round(STROKE * S * BOW_SCALE)))
    for segs in (LOOP_L, LOOP_R):
        pts = [sc(x, y) for (x, y) in sample_loop(segs)]
        d.polygon(pts, fill=WHITE)
        for a, b in zip(pts, pts[1:]):
            d.line([a, b], fill=ICE, width=w)
    kr = KNOT_R * BOW_SCALE
    d.ellipse([sc(24 - kr, BOW_CY - kr), sc(24 + kr, BOW_CY + kr)], fill=GOLD_HI)

    # gold shrink chevrons flanking the bow
    d.polygon([sc(24 - ARROW_BASE, BOW_CY - ARROW_HH),
               sc(24 - ARROW_BASE, BOW_CY + ARROW_HH),
               sc(24 - ARROW_TIP, BOW_CY)], fill=GOLD_HI)
    d.polygon([sc(24 + ARROW_BASE, BOW_CY - ARROW_HH),
               sc(24 + ARROW_BASE, BOW_CY + ARROW_HH),
               sc(24 + ARROW_TIP, BOW_CY)], fill=GOLD_HI)

    # white MW, big and readable
    font_path = pick_font()
    probe = ImageFont.truetype(font_path, 200)
    w200 = probe.getlength(TEXT)
    size_px = int(200 * (TEXT_MAX_W * S) / w200)
    font = ImageFont.truetype(font_path, size_px)
    x0, y0, x1, y1 = d.textbbox((0, 0), TEXT, font=font)
    tw, th = x1 - x0, y1 - y0
    mask = Image.new("L", (tw + 2, th + 2), 0)
    ImageDraw.Draw(mask).text((-x0 + 1, -y0 + 1), TEXT, font=font, fill=255)
    solid = Image.new("RGBA", mask.size, WHITE)
    img.paste(solid, (int(sc(24, TEXT_CY)[0] - mask.size[0] / 2),
                      int(sc(24, TEXT_CY)[1] - mask.size[1] / 2)), mask)

    ico = os.path.join(here, "badge_v8.ico")
    img.save(ico, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("wrote:", ico)
    prev = os.path.join(here, "badge_v8-preview.png")
    img.resize((256, 256), Image.LANCZOS).save(prev)
    print("wrote:", prev)


if __name__ == "__main__":
    main()