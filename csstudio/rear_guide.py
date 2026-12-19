"""Create the 5view-rear geometry line reference from the original 5view line guide (never a photograph)."""
from PIL import Image, ImageDraw

def build_rear_guide(donor_path, out_path, target_size=None):
    im = Image.open(donor_path).convert("RGBA")
    if im.size != (2828, 1590): raise ValueError("Need the 2828 x 1590 line guide")
    if im.getpixel((16, 16))[:3] != (250, 250, 250) or im.getpixel((2410, 786))[:3] != (159, 186, 198):
        raise ValueError("Unexpected guide, do not draw on a photograph")
    before = im.copy()
    S = 4
    bg, ink, light = (250, 250, 250, 255), (83, 93, 101, 255), (137, 151, 160, 255)
    t = Image.new("RGBA", (576 * S, 804 * S), bg); d = ImageDraw.Draw(t)
    def curve(start, *segs, tone=ink, w=2.8):
        points = [start]; x, y = start
        for u, v, r, s, a, b in segs:
            for n in range(1, 81):
                f = n / 80; g = 1 - f
                points.append((g**3*x + 3*g*g*f*u + 3*g*f*f*r + f**3*a, g**3*y + 3*g*g*f*v + 3*g*f*f*s + f**3*b))
            x, y = a, b
        for sign in (-1, 1):
            d.line([(round((288 + sign * x) * S), round(y * S)) for x, y in points], fill=tone, width=round(w * S), joint="curve")
    curve((0, 39), (112, 39, 181, 117, 181, 224), (181, 268, 172, 299, 162, 333), (154, 361, 135, 395, 113, 411))
    curve((170, 300), (189, 274, 202, 286, 196, 322), (192, 353, 179, 382, 166, 387), (160, 390, 154, 389, 148, 386))
    curve((180, 306), (189, 298, 187, 327, 176, 345), tone=light, w=1.75)
    curve((113, 410), (108, 453, 109, 509, 135, 555), (159, 592, 238, 615, 297, 644))
    curve((113, 411), (101, 426, 91, 443, 79, 458), (57, 451, 39, 471, 0, 469), tone=light, w=2.0)
    curve((103, 468), (92, 507, 69, 552, 50, 573), tone=light, w=1.85)
    curve((0, 554), (1, 583, 1, 645, 0, 708), tone=light, w=1.7)
    curve((200, 637), (162, 647, 121, 687, 89, 736), tone=light, w=1.85)
    t = t.resize((576, 804), Image.Resampling.LANCZOS)
    im.paste(t.crop((2, 2, 576, 804)), (2254, 788))
    for rect in [(0, 0, 2254, 1590), (2254, 0, 2828, 788)]:
        assert im.crop(rect).tobytes() == before.crop(rect).tobytes()
    out_w, out_h = 2828, 1590
    if target_size:
        parts = str(target_size).lower().split("x")
        out_w, out_h = int(parts[0]), int(parts[1])
        if (out_w, out_h) != (2828, 1590):
            im = im.resize((out_w, out_h), Image.Resampling.LANCZOS)
    im.save(out_path, format="PNG")
    return {"out": str(out_path), "size": [out_w, out_h], "geometry_id": "f8-neck-rear-v1"}
