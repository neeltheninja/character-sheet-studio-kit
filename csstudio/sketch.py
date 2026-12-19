"""Nano Banana 3 Level-2 Sketch Annotation & Normalized Coordinate Grid generator (never mutates @Image1!)."""
import json, math
import numpy as np
from PIL import Image, ImageDraw

COLOR_MAP = {
    "red": (255, 28, 28), "blue": (32, 118, 255), "green": (24, 210, 88),
    "yellow": (255, 216, 20), "cyan": (0, 224, 240), "magenta": (232, 74, 245),
}

def _nb(b, W, H):
    return [max(0, min(W, round(b[0] * W))), max(0, min(H, round(b[1] * H))),
            max(0, min(W, round(b[2] * W))), max(0, min(H, round(b[3] * H)))]

def _dashed_ellipse(draw, box, color, width):
    x0, y0, x1, y1 = box
    cx, cy, rx, ry = (x0 + x1) * 0.5, (y0 + y1) * 0.5, (x1 - x0) * 0.5, (y1 - y0) * 0.5
    deg = 0.0
    while deg < 360.0:
        a0, a1 = math.radians(deg), math.radians(min(360.0, deg + 12.0))
        draw.line([(cx + rx * math.cos(t), cy + ry * math.sin(t)) for t in np.linspace(a0, a1, 8)], fill=color, width=width)
        deg += 20.0

def _arrow(draw, p0, p1, color, width):
    draw.line([p0, p1], fill=color, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    hl = max(18, width * 4.5); hw = math.radians(26)
    draw.polygon([p1, (p1[0] - hl * math.cos(ang - hw), p1[1] - hl * math.sin(ang - hw)),
                  (p1[0] - hl * math.cos(ang + hw), p1[1] - hl * math.sin(ang + hw))], fill=color)

def draw_sketch(src_path, out_path, spec):
    """Draws colored sketch annotations onto a disposable @Image2 copy for Nano Banana 3 guided edits."""
    im = Image.open(src_path).convert("RGB"); W, H = im.size
    items = spec if isinstance(spec, list) else [spec]
    draw = ImageDraw.Draw(im); lw = max(5, round(min(W, H) * 0.0042))
    for it in items:
        col = COLOR_MAP.get(it.get("color", "blue"), (32, 118, 255))
        t = it.get("type", "box")
        if t == "dashed_circle": _dashed_ellipse(draw, _nb(it["box"], W, H), col, lw)
        elif t == "circle": draw.ellipse(_nb(it["box"], W, H), outline=col, width=lw)
        elif t == "box": draw.rectangle(_nb(it["box"], W, H), outline=col, width=lw)
        elif t == "arrow": _arrow(draw, (round(it["from"][0] * W), round(it["from"][1] * H)), (round(it["to"][0] * W), round(it["to"][1] * H)), col, lw)
    im.save(out_path, quality=94)
    return {"out": str(out_path), "size": [W, H], "marks": len(items)}

def draw_coord_grid(src_path, out_path):
    """Saves an offline percentage coordinate overlay (never sent to image models)."""
    im = Image.open(src_path).convert("RGB"); W, H = im.size
    draw = ImageDraw.Draw(im)
    for i in range(1, 20):
        x = round(W * i / 20.0)
        draw.line([(x, 0), (x, H)], fill=(0, 255, 255) if i % 2 == 0 else (0, 140, 140), width=2 if i % 2 == 0 else 1)
        if i % 2 == 0: draw.text((x + 4, 8), f"{i*5}%", fill=(255, 255, 0))
    for j in range(1, 20):
        y = round(H * j / 20.0)
        draw.line([(0, y), (W, y)], fill=(0, 255, 255) if j % 2 == 0 else (0, 140, 140), width=2 if j % 2 == 0 else 1)
        if j % 2 == 0: draw.text((8, y + 4), f"{j*5}%", fill=(255, 255, 0))
    im.save(out_path, quality=90)
    return {"out": str(out_path), "size": [W, H]}
