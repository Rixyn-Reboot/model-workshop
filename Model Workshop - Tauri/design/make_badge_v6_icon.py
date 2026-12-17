"""Generate the Model Workshop badge v6 (PREVIEW ONLY - not wired).

Completely new concept: no circle, no cog. A machined hex nut (flat-top,
the workshop staple) in a complementary indigo/amber pair - deep indigo
body with a smooth vertical machined gradient, an engraved inner hex line,
the bow at its approved v3 size in amber, shrink chevrons flanking it, and
one big readable "MW" in bright amber. Sleek, simple, workshop-plain.
Preview PNG and .ico produced; wiring waits for approval.
"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

VB = 48.0
MASTER = 1024
S = MASTER / VB

INDIGO_TOP = (44, 54, 112, 255)   # #2c3670 - machined indigo, lit edge
INDIGO_BOT = (25, 31, 71, 255)    # #191f47 - machined indigo, shadow
AMBER = (245, 168, 59, 255)       # #f5a83b - warm amber (complement)
AMBER_HI = (255, 208, 138, 255)   # #ffd08a - bright amber for marks
ENGRAVE = (90, 102, 176, 255)     # #5a66b0 - engraved inner hex line

R_HEX = 22.0                      # center-to-vertex radius, flat-top
R_INNER = 19.6                    # engraved line radius

BOW_SCALE = 0.50    # v3-era bow size, unchanged
BOW_CY = 18.5
STROKE = 2.0
KNOT_R = 5.0
ARROW_TIP = 12.6
ARROW_BASE = 15.0
ARROW_HH = 2.0

TEXT = "MW"
TEXT_CY = 31.5
TEXT_MAX_W = 18.0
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


def hex_pts(radius):
    return [(24 + radius * math.cos(math.radians(60 * k)),
             24 + radius * math.sin(math.radians(60 * k)))
            for k in range(6)]


def pick_font():
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    raise SystemExit("no usable font found")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    img = Image.new("RGBA", (MASTER, MASTER), (0, 0, 0, 0))

    # machined indigo body: vertical gradient clipped to the hex
    grad = Image.new("RGBA", (MASTER, MASTER), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for y in range(MASTER):
        t = y / (MASTER - 1)
        c = tuple(int(INDIGO_TOP[i] + (INDIGO_BOT[i] - INDIGO_TOP[i]) * t)
                  for i in range(3)) + (255,)
        gd.line([(0, y), (MASTER, y)], fill=c)
    body_mask = Image.new("L", (MASTER, MASTER), 0)
    ImageDraw.Draw(body_mask).polygon([sc(x, y) for (x, y) in hex_pts(R_HEX)], fill=255)
    img.paste(grad, (0, 0), body_mask)

    d = ImageDraw.Draw(img)

    # engraved inner hex line (precision-tool detail)
    d.polygon([sc(x, y) for (x, y) in hex_pts(R_INNER)],
              outline=ENGRAVE, width=max(1, int(round(0.8 * S))))

    # bow at approved size: amber fill, bright amber outline, amber knot
    w = max(1, int(round(STROKE * S * BOW_SCALE)))
    for segs in (LOOP_L, LOOP_R):
        pts = [sc(x, y) for (x, y) in sample_loop(segs)]
        d.polygon(pts, fill=AMBER)
        for a, b in zip(pts, pts[1:]):
            d.line([a, b], fill=AMBER_HI, width=w)
    kr = KNOT_R * BOW_SCALE
    d.ellipse([sc(24 - kr, BOW_CY - kr), sc(24 + kr, BOW_CY + kr)], fill=AMBER_HI)

    # shrink chevrons flanking the bow
    d.polygon([sc(24 - ARROW_BASE, BOW_CY - ARROW_HH),
               sc(24 - ARROW_BASE, BOW_CY + ARROW_HH),
               sc(24 - ARROW_TIP, BOW_CY)], fill=AMBER_HI)
    d.polygon([sc(24 + ARROW_BASE, BOW_CY - ARROW_HH),
               sc(24 + ARROW_BASE, BOW_CY + ARROW_HH),
               sc(24 + ARROW_TIP, BOW_CY)], fill=AMBER_HI)

    # one big readable MW
    font_path = pick_font()
    probe = ImageFont.truetype(font_path, 200)
    w200 = probe.getlength(TEXT)
    size_px = int(200 * (TEXT_MAX_W * S) / w200)
    font = ImageFont.truetype(font_path, size_px)
    x0, y0, x1, y1 = d.textbbox((0, 0), TEXT, font=font)
    tw, th = x1 - x0, y1 - y0
    mask = Image.new("L", (tw + 2, th + 2), 0)
    ImageDraw.Draw(mask).text((-x0 + 1, -y0 + 1), TEXT, font=font, fill=255)
    solid = Image.new("RGBA", mask.size, AMBER_HI)
    img.paste(solid, (int(sc(24, TEXT_CY)[0] - mask.size[0] / 2),
                      int(sc(24, TEXT_CY)[1] - mask.size[1] / 2)), mask)

    ico = os.path.join(here, "badge_v6.ico")
    img.save(ico, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("wrote:", ico)
    prev = os.path.join(here, "badge_v6-preview.png")
    img.resize((256, 256), Image.LANCZOS).save(prev)
    print("wrote:", prev)


if __name__ == "__main__":
    main()