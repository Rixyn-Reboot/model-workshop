"""Generate the Model Workshop badge icon.

Design: a gold cog ring (the workshop machinery), a deep-plum disc (the
Midnight Glam background), the app's pink/gold bow centered on the disc,
and two small gold arrows squeezing inward at the sides (the "shrink"
cue for LoRa/adapter compression). Official-badge look, transparent
outside the cog.

Geometry lives in a 48-unit viewBox (same as the app's favicon SVG),
scaled to a 1024 master, saved as a multi-size .ico plus a 256 preview.
"""
import math
import os

VB = 48.0
MASTER = 1024
S = MASTER / VB

GOLD = (242, 196, 109, 255)    # #f2c46d - app gold
PINK = (255, 79, 178, 255)     # #ff4fb2 - app accent
PLUM = (20, 18, 31, 255)       # #14121f - Midnight Glam deep background

N_TEETH = 10
R_OUT = 23.0      # cog tooth tip radius
R_ROOT = 19.8     # cog root radius
R_DISC = 17.6     # plum disc radius (leaves a gold rim)
BOW_SCALE = 0.62  # bow fitted inside the disc
STROKE = 2.0      # bow outline width (viewBox units, as in the SVG)

# Bow loops from the favicon SVG, as cubic beziers (viewBox 0 0 48 48).
LOOP_L = [((24, 24), (14, 8), (3, 10), (4, 22)),
          ((4, 22), (5, 34), (16, 32), (24, 24))]
LOOP_R = [((24, 24), (34, 8), (45, 10), (44, 22)),
          ((44, 22), (43, 34), (32, 32), (24, 24))]
KNOT_R = 5.0      # gold knot radius (viewBox units)

# Shrink arrows: small gold triangles pointing inward at the bow.
ARROW_TIP = 13.6   # distance from center to arrow tip
ARROW_BASE = 16.6  # distance from center to arrow base
ARROW_HH = 2.4     # arrow half-height


def sc(x, y):
    return (x * S, y * S)


def bow_pt(x, y):
    """Scale a viewBox point by BOW_SCALE about the center (24, 24)."""
    return (24 + (x - 24) * BOW_SCALE, 24 + (y - 24) * BOW_SCALE)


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
    """One closed polygon tracing the cog: root arc, tooth, root arc..."""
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


def main():
    from PIL import Image, ImageDraw
    here = os.path.dirname(os.path.abspath(__file__))
    img = Image.new("RGBA", (MASTER, MASTER), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # gold cog body
    d.polygon([sc(x, y) for (x, y) in gear_polygon()], fill=GOLD)
    # plum disc inside the cog
    d.ellipse([sc(24 - R_DISC, 24 - R_DISC), sc(24 + R_DISC, 24 + R_DISC)], fill=PLUM)

    # bow: pink fill, gold outline, gold knot
    w = max(1, int(round(STROKE * S * BOW_SCALE)))
    for segs in (LOOP_L, LOOP_R):
        pts = [sc(x, y) for (x, y) in sample_loop(segs)]
        d.polygon(pts, fill=PINK)
        for a, b in zip(pts, pts[1:]):
            d.line([a, b], fill=GOLD, width=w)
    kr = KNOT_R * BOW_SCALE
    d.ellipse([sc(24 - kr, 24 - kr), sc(24 + kr, 24 + kr)], fill=GOLD)

    # shrink arrows (left points right, right points left)
    d.polygon([sc(24 - ARROW_BASE, 24 - ARROW_HH),
               sc(24 - ARROW_BASE, 24 + ARROW_HH),
               sc(24 - ARROW_TIP, 24)], fill=GOLD)
    d.polygon([sc(24 + ARROW_BASE, 24 - ARROW_HH),
               sc(24 + ARROW_BASE, 24 + ARROW_HH),
               sc(24 + ARROW_TIP, 24)], fill=GOLD)

    ico = os.path.join(here, "badge.ico")
    img.save(ico, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    prev = os.path.join(here, "badge-preview.png")
    img.resize((256, 256), Image.LANCZOS).save(prev)
    print("wrote:", ico)
    print("wrote:", prev)


if __name__ == "__main__":
    main()