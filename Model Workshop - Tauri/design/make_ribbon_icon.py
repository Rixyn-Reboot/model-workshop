"""Generate the Model Workshop ribbon-bow icon (from the app UI's favicon SVG).

The bow is the app's own brand mark: two mirrored loops in hot pink with a
gold stroke and a gold knot, exactly as the inline favicon SVG in the web UI
(the <link rel="icon"> in index.html). Drawn at 1024 and saved as a
multi-size .ico (16..256) for desktop shortcuts, plus a 256 preview PNG.
"""
import os

VB = 48.0            # SVG viewBox
MASTER = 1024        # high-res master
S = MASTER / VB      # scale factor

PINK = (255, 79, 178, 255)    # #ff4fb2 - app accent (Midnight Glam)
GOLD = (242, 196, 109, 255)   # #f2c46d - app gold
STROKE = 2.0                  # SVG stroke-width (viewBox units)

# Loop paths from the favicon SVG (viewBox 0 0 48 48), as cubic beziers.
LOOP_L = [((24, 24), (14, 8), (3, 10), (4, 22)),
          ((4, 22), (5, 34), (16, 32), (24, 24))]
LOOP_R = [((24, 24), (34, 8), (45, 10), (44, 22)),
          ((44, 22), (43, 34), (32, 32), (24, 24))]
KNOT = (24.0, 24.0, 5.0)      # cx, cy, r


def cubic(p0, p1, p2, p3, t):
    mt = 1.0 - t
    x = (mt ** 3 * p0[0] + 3 * mt * mt * t * p1[0]
         + 3 * mt * t * t * p2[0] + t ** 3 * p3[0])
    y = (mt ** 3 * p0[1] + 3 * mt * mt * t * p1[1]
         + 3 * mt * t * t * p2[1] + t ** 3 * p3[1])
    return (x * S, y * S)


def sample_loop(segs, n=360):
    pts = []
    for (p0, p1, p2, p3) in segs:
        for i in range(n + 1):
            pts.append(cubic(p0, p1, p2, p3, i / n))
    return pts


def main():
    from PIL import Image, ImageDraw
    here = os.path.dirname(os.path.abspath(__file__))
    img = Image.new("RGBA", (MASTER, MASTER), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    w = max(1, int(round(STROKE * S)))
    for segs in (LOOP_L, LOOP_R):
        pts = sample_loop(segs)
        d.polygon(pts, fill=PINK)
        for a, b in zip(pts, pts[1:]):
            d.line([a, b], fill=GOLD, width=w)
    cx, cy, r = KNOT
    d.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S], fill=GOLD)
    ico = os.path.join(here, "ribbon.ico")
    img.save(ico, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    prev = os.path.join(here, "ribbon-icon-preview.png")
    img.resize((256, 256), Image.LANCZOS).save(prev)
    print("wrote:", ico)
    print("wrote:", prev)


if __name__ == "__main__":
    main()