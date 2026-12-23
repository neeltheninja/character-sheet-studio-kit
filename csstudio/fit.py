"""Body-fit guides and checks for character sheets.

Two rules for every person. The two left panels are filled by the body: the top edge of the image cuts at the chin and the
shoes stand just above the bottom edge, never smaller, never with a head. The faces are never narrowed to make room for a
body. So a body that does not fit the official 16:9 sheet gets a 21:9 sheet: body panels as wide as this body needs, and all
the remaining width for the close-ups, which are then larger than official, never smaller.

fit-guide  draws that guide from real proportions and writes the prompt clauses that belong to it
fit-check  measures a returned sheet against it, panel by panel
Geometry is in reference pixels, 1590 tall; a 16:9 sheet is 2828 wide and a 21:9 sheet 3710. Body numbers are fractions of standing height."""
import json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator as P
from .joins import measure_joins
from .landmarks import eyes_in_faces
from .layouts import FACES, H0, LAYOUTS, W0, WIDE, scale_layout, to_lab

Q = 2                                                            # working supersample
SOLE = 0.965                                                     # sole line
SIDE, TIGHT = 0.07, 0.03                                         # clear wall each side of the widest point: aimed for, and the least allowed
ASSETS = Path(__file__).resolve().parent / "assets"
ART = {"3view": "guide_f3_neck_v1.png", "5view": "guide_f8_neck_v1.png", "5view-rear": "guide_f8_neck_rear_v1.png"}

# official close-up art: file, crop box, head axis x, crown y, crown-to-chin height, half-width with ears
HEADS = {
    "center3": ("guide_f3_neck_v1.png", (1420, 0, 2822, 1590), 2120.5, 16, 1216, 440),
    "center5": ("guide_f8_neck_v1.png", (1078, 0, 2246, 1590), 1661.5, 16, 1216, 440),
    "upper": ("guide_f8_neck_v1.png", (2258, 0, 2828, 780), 2544, 33, 457, 181),
    "lower": ("guide_f8_neck_v1.png", (2258, 792, 2828, 1590), 2535, 819, 457, 181),
    "rear_head": ("guide_f8_neck_rear_v1.png", (2258, 792, 2828, 1590), 2540, 824, 457, 198),
}

# y: chin line, shoulder, armpit, waist, crotch, knee, ankle | arm: elbow, wrist, fingertip
# hw: half-width at neck, shoulder, armpit, waist, hip | *_x: limb centre from body axis | *_g: girth vs a lean adult
PRESETS = {
    "toddler_2_3": dict(y=[.210, .235, .315, .440, .610, .775, .945], arm=[.415, .525, .615], hw=[.036, .128, .131, .100, .104],
                        arm_x=[.130, .142, .146], arm_g=[1.45, 1.35, 1.30], leg_x=[.052, .050, .052], leg_g=[1.45, 1.30, 1.20]),
    "child_4_6": dict(y=[.190, .215, .290, .410, .565, .745, .945], arm=[.395, .510, .610], hw=[.033, .120, .122, .087, .096],
                      arm_x=[.122, .133, .137], arm_g=[1.20, 1.18, 1.18], leg_x=[.049, .047, .048], leg_g=[1.20, 1.10, 1.02]),
    "child_7_9": dict(y=[.175, .205, .275, .390, .535, .725, .945], arm=[.385, .505, .610], hw=[.0316, .116, .118, .0788, .0914],
                      arm_x=[.1183, .1292, .1325], arm_g=[1.06, 1.08, 1.11], leg_x=[.0478, .0456, .0456], leg_g=[1.04, .96, .93]),
    "youth_10_12": dict(y=[.162, .193, .262, .380, .515, .720, .948], arm=[.380, .500, .615], hw=[.030, .108, .110, .073, .086],
                        arm_x=[.104, .112, .114], arm_g=[1.00, 1.00, 1.05], leg_x=[.047, .045, .0455], leg_g=[1.00, .95, .92]),
    "adult_lean": dict(y=[.130, .172, .259, .389, .5385, .737, .938], arm=[.380, .495, .558], hw=[.0293, .1014, .1031, .0687, .0839],
                       arm_x=[.0970, .1040, .1059], arm_g=[1.00, 1.00, 1.00], leg_x=[.0451, .0451, .0451], leg_g=[1.00, 1.00, 1.00]),
    "adult_average": dict(y=[.140, .178, .255, .385, .530, .730, .945], arm=[.378, .500, .610], hw=[.032, .108, .110, .078, .088],
                          arm_x=[.106, .113, .115], arm_g=[1.08, 1.05, 1.05], leg_x=[.049, .046, .047], leg_g=[1.10, 1.02, .98]),
    "adult_broad": dict(y=[.145, .180, .255, .375, .530, .725, .950], arm=[.375, .495, .615], hw=[.050, .158, .160, .122, .130],
                        arm_x=[.176, .190, .193], arm_g=[1.50, 1.35, 1.30], leg_x=[.066, .060, .060], leg_g=[1.55, 1.35, 1.15]),
    "adult_plus": dict(y=[.145, .182, .262, .385, .540, .730, .950], arm=[.380, .500, .610], hw=[.045, .143, .155, .160, .166],
                       arm_x=[.183, .200, .205], arm_g=[1.75, 1.45, 1.30], leg_x=[.078, .066, .062], leg_g=[2.05, 1.60, 1.20]),
    "adult_dwarfism": dict(y=[.205, .235, .330, .500, .655, .800, .945], arm=[.435, .550, .645], hw=[.0458, .155, .158, .108, .122],
                           arm_x=[.152, .163, .166], arm_g=[1.75, 1.60, 1.60], leg_x=[.0673, .0660, .0667], leg_g=[1.81, 1.67, 1.54]),
}
LEVEL = {"neck": 0, "shoulder": 1, "armpit": 2, "waist": 3, "crotch": 4, "knee": 5, "ankle": 6}
# what the prompt says about the body; everything named here is below the chin
BODY = {
    "toddler_2_3": "the body of a real toddler of two or three, soft and compact, with a round tummy and short limbs",
    "child_4_6": "the body of a real child of four to six, with narrow shoulders, a small straight torso and short slim limbs",
    "child_7_9": "the body of a real child of seven to nine, with narrow shoulders, a small straight torso and short slim limbs",
    "youth_10_12": "the body of a real child of ten to twelve, slight, with narrow shoulders and slim limbs",
    "adult_lean": "a lean adult build",
    "adult_average": "an average adult build",
    "adult_broad": "a broad, heavily built adult with a thick neck, wide shoulders, a deep chest, and thick arms and legs",
    "adult_plus": "a plus-size adult with a full waist and hips, soft rounded arms and thick thighs",
    "adult_dwarfism": "an adult with dwarfism, with an average-length, sturdy torso, short upper arms and thighs, broad hands, clearly a mature adult",
}

# the same landmarks measured in the official f3-neck-v1 body art, px
TY = [0, 75, 229, 460, 725, 1077, 1434, 1544]
AY = [229, 443, 648, 760]
THW = [52, 180, 183, 122, 149]
ARM_AXIS = P([229, 330, 540, 690, 775], [156, 161, 178, 187, 188])
ARM_SPLIT = ([231, 330, 390, 420, 460, 480, 510, 540, 570, 600, 630, 660, 690, 720, 775],
             [130, 130, 131, 132, 133, 137, 140, 144, 148, 152, 155, 155, 153, 154, 158])
T_STATURE, LEG = 1775.0, 80.0
CLOTH, PROP, HEADPIECE, RULE = [150, 120, 70], [80, 90, 150], [90, 130, 60], (196, 182, 160)


@lru_cache(None)
def load_art(name):
    im = cv2.imread(str(ASSETS / name), cv2.IMREAD_COLOR)
    if im is None or im.shape[:2] != (H0, W0):
        raise FileNotFoundError(f"missing or resized guide art: {name}")
    return im


@lru_cache(None)
def donor_parts(front):
    """Official body art -> trunk+legs mask, arms mask, interior detail lines, axis x."""
    x0, x1, c0 = (0, 707, 353.5) if front else (707, 1408, 352.5)
    g = cv2.cvtColor(load_art(ART["3view"]), cv2.COLOR_BGR2GRAY)[:, x0:x1]
    k3 = np.ones((3, 3), np.uint8)
    ff = np.pad(cv2.dilate((g < 175).astype(np.uint8), k3), ((0, 1), (1, 1)))
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, ff.shape[0] - 1), 2)
    body = cv2.erode((ff[:-1, 1:-1] != 2).astype(np.uint8), k3)
    soft = (g < 235).astype(np.uint8) & cv2.erode(body, np.ones((13, 13), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(soft, connectivity=8)
    for k in range(1, n):
        if g[lab == k].min() < 135 or (st[k, 2] < 30 and st[k, 3] < 60):
            soft[lab == k] = 0
    dx = np.abs(np.arange(body.shape[1]) - c0)
    soft[230:775][:, dx > 118] = 0
    trunk, arms = body.astype(np.float32), np.zeros(body.shape, np.float32)
    for y in range(231, 775):
        out = dx > np.interp(y, *ARM_SPLIT) + 0.5
        arms[y, out] = trunk[y, out]
        trunk[y, out] = 0
    return trunk, arms, soft.astype(np.float32), c0


def draw_body(front, p, S, colw, cx=None):
    """The body from the chin line (y=0) down, at stature S px. cx: body axis in the column."""
    trunk, arms, soft, c0 = donor_parts(front)
    cx = colw / 2 if cx is None else cx
    y0 = p["y"][0]
    td = [(v - y0) * S for v in p["y"] + [1.0]]
    ad = [(v - y0) * S for v in [p["y"][2]] + p["arm"]]
    s = [h * S / t for h, t in zip(p["hw"], THW)]
    g = S / T_STATURE
    smap = P(td[:5], s)
    leg_a = P(td[4:], [LEG * s[4]] + [v * S for v in p["leg_x"]])
    leg_k = P(td[4:], [s[4]] + [v * g for v in p["leg_g"]])
    arm_a = P(ad, [156 * s[2]] + [v * S for v in p["arm_x"]])
    arm_k = P(ad, [s[2]] + [v * g for v in p["arm_g"]])
    inv_t, inv_a = P(td, TY), P(ad, AY)
    yy, xx = np.arange(H0 * Q) / Q, np.arange(int(colw * Q)) / Q - cx
    side, ax = np.sign(xx)[None], np.abs(xx)[None]

    def remap(im, mx, my):
        return cv2.remap(im, (c0 + side * mx).astype(np.float32), np.repeat(my[:, None], len(xx), 1).astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    yc = np.clip(yy, 0, td[-1])
    ys = np.where(yy <= td[-1] + 6, inv_t(yc) + (yy - yc), 5000)
    ly = np.clip(yy, td[4], td[-1])
    mx = np.where(yy[:, None] <= td[4], ax / smap(np.clip(yy, 0, td[4]))[:, None], LEG + (ax - leg_a(ly)[:, None]) / leg_k(ly)[:, None])
    ya = np.clip(yy, ad[0], ad[-1])
    ysa = np.where((yy >= ad[0]) & (yy <= ad[-1] + 8), inv_a(ya) + (yy - ya), 5000)
    mxa = ARM_AXIS(np.clip(ysa, 229, 775))[:, None] + (ax - arm_a(ya)[:, None]) / arm_k(ya)[:, None]
    t, a = remap(trunk, mx, ys), remap(arms, mxa, ysa)
    inner = cv2.morphologyEx((a > .5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) * (t > .5)
    inner[:int((ad[0] + .04 * S) * Q)] = 0  # an arm resting against a full body keeps its inner line
    return np.maximum(t, a), np.maximum(remap(soft, mx, ys), inner.astype(np.float32))


def garment_shape(p, g, half):
    """Half-width profile of a loose outer layer, as [(y, half)] in stature fractions. From the crown it enters at the top edge."""
    top, hem, chin = g.get("top", "shoulder"), float(g.get("hem", .97)), p["y"][0]
    if top == "crown":
        ys, hs = [chin, p["y"][1] + .02, p["y"][3], hem], [.075, p["hw"][1] * 1.06, max(p["hw"][1] * 1.10, half * .72), half]
    else:
        lv = max(chin, p["y"][LEVEL[top]] if isinstance(top, str) else float(top))
        if not lv < hem <= 1.0:
            raise ValueError("garment hem must sit below its top and no lower than the floor (1.0)")
        h0 = float(g.get("top_half", np.interp(lv, p["y"][:5], [.065] + [v * 1.08 for v in p["hw"][1:]])))
        t = np.linspace(0, 1, 12)
        ys, hs = lv + (hem - lv) * t, h0 + (half - h0) * t ** 1.2
    y = np.linspace(ys[0], ys[-1], 40)
    return list(zip(y, P(ys, hs)(y)))


def silhouette_line(canvas, mask, ox, colour, thick, min_area=6000):
    b = cv2.copyMakeBorder(mask, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
    b = (cv2.GaussianBlur(b, (0, 0), 4.5) > .5).astype(np.uint8)
    line = np.zeros_like(b)
    for c in cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) > min_area:
            cv2.polylines(line, [c], True, 255, thick, cv2.LINE_AA)
    b, line = b[24:-24, 24:-24], line[24:-24, 24:-24].astype(np.float32)[..., None] / 255
    roi = canvas[:, ox:ox + mask.shape[1]].astype(np.float32)
    canvas[:, ox:ox + mask.shape[1]] = (roi * (1 - line) + np.float32(colour) * line).astype(np.uint8)
    return b


def place_head(out, key, panel, s, crown):
    """Official close-up art at scale s, centred in its panel with the crown at y=crown. Returns axis x, crown y, head height, half-width."""
    name, (x0, y0, x1, y1), ax, cy, hh, half = HEADS[key]
    art = cv2.resize(load_art(name)[y0:y1, x0:x1], None, fx=s * Q, fy=s * Q, interpolation=cv2.INTER_AREA if s * Q < 1 else cv2.INTER_CUBIC)
    axis = (panel[0] + panel[2]) / 2
    ox, oy = round((axis - (ax - x0) * s) * Q), round((crown - (cy - y0) * s) * Q)
    px0, py0, px1, py1 = panel[0] * Q + 6, panel[1] * Q + 6, panel[2] * Q - 6, panel[3] * Q
    a, b, c, d = max(px0, ox), min(px1, ox + art.shape[1]), max(py0, oy), min(py1, oy + art.shape[0])
    out[c:d, a:b] = art[c - oy:d - oy, a - ox:b - ox]
    g = cv2.cvtColor(art, cv2.COLOR_BGR2GRAY)
    for edge, inner, x_from, x_to in ((3, 63, a, px0), (g.shape[1] - 4, g.shape[1] - 64, b, px1)):
        gap = abs(x_to - x_from)
        ye, yi = np.where(g[:, edge] < 170)[0], np.where(g[:, inner] < 170)[0]
        if gap > 2 and len(ye) and len(yi):  # carry the shoulder line on to the panel edge
            y, slope = ye.mean(), (ye.mean() - yi[np.argmin(np.abs(yi - ye.mean()))]) / 60
            cv2.line(out, (int(x_from), int(oy + y)), (int(x_to), int(oy + y + slope * gap)), art[int(y), edge].tolist(), max(2, int(len(ye) * .8)), cv2.LINE_AA)
    return axis, crown, hh * s, half * s


def draw_cover(out, panel, head, headwear, veil):
    """Reach of a headpiece, veil or raised hood around one close-up head."""
    x0, y0, x1, y1 = (int(v * Q) for v in panel)
    roi, (ax, cy, hh, half) = out[y0:y1, x0 + 4:x1 - 4], head
    line = lambda pts, col, shut: cv2.polylines(roi, [np.int32([(x * Q - x0 - 4, y * Q - y0) for x, y in pts])], shut, col, 6 if hh > 600 else 4, cv2.LINE_AA)
    if veil:
        t, w = [-.05, .03, .22, .60, .95, 1.25, 1.75], [0, .72, 1.12, 1.24, 1.32, 1.52, 2.1]
        k, q = np.linspace(0, 1, 80), np.linspace(0, 1, 7)
        xs, ys = P(q, w)(k) * half, cy + P(q, t)(k) * hh
        line([(ax - x, y) for x, y in zip(xs[::-1], ys[::-1])] + [(ax + x, y) for x, y in zip(xs, ys)], CLOTH, False)
    if headwear:
        rx, base, top = headwear["half"] * hh, cy + .22 * hh, cy - headwear["rise"] * hh
        a = np.linspace(0, np.pi, 60)
        line([(ax + rx * np.cos(v), base - (base - top) * np.sin(v)) for v in a] + [(ax - rx * np.cos(v), base + .05 * hh * np.sin(v)) for v in a], HEADPIECE, True)


def draw_closeups(out, layout, cfg, headwear, veil):
    """Redraw every close-up inside its official-size panel, with room for a headpiece or veil."""
    rise, wide = (headwear["rise"], headwear["half"]) if headwear else (.05 if veil else 0, 0)
    for name, panel in cfg["portraits"].items():
        x0, y0, x1, y1 = panel
        big = name == "center"
        key = ("center3" if layout == "3view" else "center5") if big else name
        hh, half = HEADS[key][4:6]
        w, h = x1 - x0, y1 - y0
        clear = .015 * h if big else .03 * h
        s = min(1.0, .47 * w / max(wide * hh, 1.13 * half if veil else 0, 1), (h - clear) / (hh * (1 + (.20 if big else .35) + rise)))
        head = place_head(out, key, panel, s, y0 + clear + rise * hh * s)
        draw_cover(out, panel, head, headwear, veil)
    bx, rx, ry = cfg["body_join_x"] * Q, cfg["right_join_x"], cfg["right_split_y"]
    cv2.line(out, (bx, 0), (bx, H0 * Q), RULE, 5)
    if rx:
        cv2.line(out, (rx * Q, 0), (rx * Q, H0 * Q), RULE, 5)
        cv2.line(out, (rx * Q, ry * Q), (cfg["width"] * Q, ry * Q), RULE, 5)


def geometry_text(layout, cfg, guide):
    """Tells the engine what the guide is. Goes into the prompt as it stands."""
    mid, bx, cx, sy, W = cfg["bisector_x"], cfg["body_join_x"], cfg["right_join_x"], cfg["right_split_y"], cfg["width"]
    t = (f"{guide} is the complete layout of this one image and sets placement only ({cfg['geometry_id']}, {W}×{H0}). "
         f"The two left panels hold only bodies, cut at the chin by the top edge of the image: the front body fills x=0–{mid} and the back of the same body fills x={mid}–{bx}, both from the top edge down to the shoes at the bottom. "
         "They stand side by side on one continuous floor against one continuous wall, with no line or change of tone between them. ")
    if cx is None:
        t += f"On the right, one straight-on frontal close-up, x={bx}–{W}, whole crown to neckline, both ears in frame. No three-quarter portraits or extra views. "
    else:
        t += (f"Straight-on frontal close-up in the centre, x={bx}–{cx}, whole crown to neckline. "
              f"Right column x={cx}–{W}: above y={sy}, turn 20–30° toward screen-left, both eyes visible. Below y={sy}: ")
        t += ("medium close-up. Directly behind at 180°, eye-level angle, camera at the subject's eye height, neutral perspective. Centre the back of the head over level "
              "shoulders. Show the whole crown or headpiece, back hair and upper back; no face or profile. " if "rear_head" in cfg["portraits"] else
              "the opposite real turn, 20–30° toward screen-right, both eyes visible. ")
    return t + "Remove all guide lines, outlines and dividers."


def framing_text(at, body, identity, garment, prop, headwear, veil):
    """The A0-B clause for this guide, with its measured levels filled in."""
    pct = lambda k: f"{round(100 * at[k])}%"
    t = ("Strict neck-down crop at y=0 across both left body views: the top edge of the image cuts straight across at the chin, so each view starts at the neck and collar, with zero head, "
         "face, mouth, hair crown or ears entering frame. Each body fills its whole panel from that top edge to the bottom edge, the shoes standing just above the bottom of the image, "
         f"with only a narrow clear strip of wall beside every sleeve and hand, so nothing is cut by a panel edge. Both follow the guide's exact body proportions: {body}. "
         f"Shoulders at about {pct('shoulder')} of the image height, fingertips at {pct('fingertip')}, knees at {pct('knee')}, soles on one shared floor line at {pct('sole')}. "
         "Same scale in both views, a clear strip of the same wall between them. Never lengthen or slim the body. ")
    if garment and veil:
        name = garment.get("name", "veil")
        t += (f"In the front body view the {name} shows only behind the body, falling down both sides to the floor. In the back body view it hangs between the camera and the body: it falls straight and loose from the top edge of "
              f"the image over the shoulders, covers the back, hips and legs, and its hem lies flat on the floor around the heels, whole inside its own panel. How the {name} sits on the head is seen only in the close-ups; "
              "from directly behind it covers the hair. ")
    elif garment:
        t += f"The {garment.get('name', 'outer garment')} hangs close and natural, inside the outline drawn in the guide, its whole hem visible. "
    if prop:
        hand = "right" if prop["side"] == "viewer_left" else "left"
        near, far = ("left", "right") if prop["side"] == "viewer_left" else ("right", "left")
        t += f"The {prop.get('name', 'prop')} is held upright and close to the body in the {hand} hand, on the viewer's {near} in the front view and the viewer's {far} from behind"
        t += "; it runs up out of the top edge of the image, exactly like the head. " if prop["cut"] else ", whole from top to bottom. "
    if headwear:
        t += f"The {headwear.get('name', 'headpiece')} is seen only in the close-ups, whole in each, with clear wall above it. "
    if garment or prop or headwear:
        t += "The guide's outlines for clothing, headwear and props mark their reach only. "
    return t + f"Every face fills its own panel at its natural width: never narrow or stretch a face. The guide's close-ups set position and size only; facial proportions come from {identity}."


def build_fit_guide(preset, out_path, report_path, layout, garment=None, prop=None, headwear=None, overrides=None,
                    height=2160, mask_out=None, body=None, identity="@Image1"):
    """layout: the one the user chose; its panels never change. Only the two body panels, and with them the sheet, get as wide as this body needs."""
    p = {k: list(v) for k, v in PRESETS[preset].items()}
    for k, v in (overrides or {}).items():
        if k not in p or len(v) != len(p[k]):
            raise ValueError(f"override {k}: expected {len(p.get(k, []))} numbers")
        p[k] = [float(x) for x in v]
    chin = p["y"][0]
    S = SOLE * H0 / (1 - chin)  # always: chin at the top edge, soles on the floor line
    veil = bool(garment) and garment.get("top") == "crown"
    if headwear:
        headwear = dict(rise=.25, half=.45) | headwear
        if not (0 <= headwear["rise"] <= 1.2 and .3 <= headwear["half"] <= 1.2):
            raise ValueError("headwear rise and half are fractions of head height: rise 0-1.2, half 0.3-1.2")
    if prop:
        prop = dict(side="viewer_left", bottom=0.0, half=.02) | prop
        if prop["side"] not in ("viewer_left", "viewer_right"):
            raise ValueError("prop side must be viewer_left or viewer_right, as seen in the front view")
        prop.setdefault("x", p["arm_x"][2] + (0 if prop["half"] <= .04 else prop["half"] + .01))
        prop["cut"] = bool(prop["top"] > 1 - chin)  # taller than the chin: it leaves through the top edge

    # the widest this body, garment and prop reach on each side of the body axis
    xs = np.where((draw_body(True, p, 1500, 1400)[0] > .5).any(0))[0]
    bare = (xs.max() - xs.min()) / Q / 1500 / 2
    official = LAYOUTS[layout]
    most = (WIDE - FACES[layout]) // 2                          # widest body panel, on a 21:9 sheet
    room = most * (1 - 2 * TIGHT) / S / 2                       # and the half-width that fits in it
    tucked, ask = {}, []
    if bare > room:
        ask.append(f"this body needs {2 * bare * S / (1 - 2 * TIGHT):.0f} px per body panel at full height and {layout} can give {most}: use 3view")
    g_half = float(garment["half"]) if garment else 0.0
    if g_half > max(room, bare):
        fitted = max(room, bare)
        tucked["garment_half"] = [round(g_half, 3), round(fitted, 3)]
        if fitted < .78 * g_half:
            ask.append(f"the garment spreads {2 * g_half:.2f} of standing height and {2 * fitted:.2f} fits: accept it drawn closer, or give it its own garment sheet")
        g_half = fitted
    left = right = max(bare, g_half)
    if prop:
        reach = prop["x"] + prop["half"] + .004
        limit = max(2 * room - right, right)
        if reach > limit:
            tucked["prop_x"] = [round(prop["x"], 3), round(float(limit - prop["half"] - .004), 3)]
            prop["x"], reach = tucked["prop_x"][1], limit
            if prop["x"] < prop["half"]:
                ask.append("the prop would hide the middle of the costume: give it its own prop sheet, or accept it held in front")
        left, right = (max(left, reach), right) if prop["side"] == "viewer_left" else (left, max(right, reach))
    need = (left + right) * S
    wide = need > official["bisector_x"] * (1 - 2 * TIGHT)
    Wc, col = (WIDE, int(round(min(need / (1 - 2 * SIDE), most)))) if wide else (W0, official["bisector_x"])
    joins = {"bisector_x": col, "body_join_x": 2 * col}
    if official["right_join_x"]:  # centre and right column keep their official ratio
        joins |= {"right_join_x": 2 * col + round((Wc - 2 * col) * (official["right_join_x"] - official["body_join_x"]) / FACES[layout]), "right_split_y": official["right_split_y"]}
    cfg = scale_layout(layout, Wc, H0, joins)

    paper = tuple(int(v) for v in load_art(ART["3view"])[800, 8])
    out = np.full((H0 * Q, Wc * Q, 3), paper, np.uint8)
    if wide or headwear or veil:
        draw_closeups(out, layout, cfg, headwear, veil)
    else:  # official close-ups, untouched
        faces = load_art(ART[layout])[:, W0 - FACES[layout] - 3:]
        faces = cv2.resize(faces, None, fx=Q, fy=Q, interpolation=cv2.INTER_CUBIC)
        out[:, -faces.shape[1]:] = faces
    cv2.rectangle(out, (0, 0), ((2 * col - 4) * Q, H0 * Q), paper, -1)
    full_mask, ext = np.zeros((H0 * Q, Wc * Q), np.uint8), []
    gshape = garment_shape(p, garment, g_half) if garment else None
    floor_y = SOLE * H0
    Y = lambda v: floor_y - (1 - v) * S
    for i in (0, 1):
        flip = 1 if i == 0 else -1  # the rear view mirrors the sides
        cx = col / 2 + flip * (left - right) / 2 * S
        shape, detail = draw_body(i == 0, p, S, col, cx)
        ox, w = i * col * Q, (col - 4 * i) * Q
        fa = np.clip(cv2.GaussianBlur(detail[:, :w], (0, 0), 1.0), 0, 1)[..., None]
        roi = out[:, ox:ox + w].astype(np.float32)
        out[:, ox:ox + w] = (roi * (1 - fa) + np.float32([178, 166, 152]) * fa).astype(np.uint8)
        solid = silhouette_line(out, shape[:, :w], ox, [100, 88, 76], 7)
        if gshape:
            pts = [(cx - h * S, Y(y)) for y, h in gshape] + [(cx + h * S, Y(y)) for y, h in reversed(gshape)]
            m = cv2.fillPoly(np.zeros_like(shape), [np.int32(np.round(np.array(pts) * Q))], 1.0)
            solid = np.maximum(solid, silhouette_line(out, m[:, :w], ox, CLOTH, 6))
        if prop:
            px = cx + flip * (-1 if prop["side"] == "viewer_left" else 1) * prop["x"] * S
            m = np.zeros_like(shape)
            cv2.rectangle(m, (int((px - prop["half"] * S) * Q), max(-9, int((floor_y - prop["top"] * S) * Q))), (int((px + prop["half"] * S) * Q), int((floor_y - prop["bottom"] * S) * Q)), 1.0, -1)
            solid = np.maximum(solid, silhouette_line(out, m[:, :w], ox, PROP, 6, 60))
        full_mask[:, ox:ox + w] = solid
        ys, xs = np.where(solid)
        ext.append((xs.max() - xs.min()) / Q)
    at = dict(shoulder=Y(p["y"][1]) / H0, fingertip=Y(p["arm"][2]) / H0, knee=Y(p["y"][5]) / H0, sole=SOLE)
    W, H = round(height * (21 / 9 if wide else 16 / 9)), height
    fit = dict(layout=layout, geometry_id=cfg["geometry_id"], sheet=[Wc, H0], pixels=[W, H], aspect="21:9" if wide else "16:9",
               call="guide FIRST in image_urls, aspect_ratio left out: the sheet takes the guide's 21:9 shape" if wide else "guide LAST in image_urls, aspect_ratio 16:9", body_fit_mode="edge_neck_fitted_v1", verdict="ASK" if ask else "TUCKED" if tucked else "OK", ask=ask, tucked=tucked,
               body_panel_px=col, official_body_panel_px=official["bisector_x"], faces_vs_official=round((Wc - 2 * col) / FACES[layout], 2), joins=joins, panels={k: list(v) for k, v in cfg["rear_panels"].items()},
               preset=preset, garment=garment, prop=prop, headwear=headwear, sole_frac=SOLE,
               body_wh=round(float(2 * bare * S / floor_y), 4), outline_wh=round(float(ext[0] / floor_y), 4), neck_wh=round(2 * p["hw"][0] * S / floor_y, 4),
               shoulder_wh=round(2 * p["hw"][1] * S / floor_y, 4), shoulder_y_frac=round(Y(p["y"][2]) / H0, 4), proportions=p,
               prompt=dict(geometry=geometry_text(layout, cfg, "@Image1" if wide else "The last reference"), framing=framing_text(at, body or BODY[preset], identity, garment, prop, headwear, veil)))
    cv2.imwrite(str(out_path), cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA))
    if mask_out:
        cv2.imwrite(str(mask_out), cv2.resize(full_mask * 255, (W, H), interpolation=cv2.INTER_AREA))
    Path(report_path).write_text(json.dumps(fit, indent=1, ensure_ascii=False), encoding="utf-8")
    return {k: v for k, v in fit.items() if k != "proportions"}


def figure_mask(q, kit):
    """One body panel -> the figure. The wall is read row by row from both sides, so a grey coat on a grey wall is still found;
    around the feet the threshold is higher, so soft floor shadows are not counted as shoes."""
    H, colw = q.shape[:2]
    e = max(6, colw // 50)
    side = lambda a: ndi.median_filter(np.median(a, 1), size=(31, 1), mode="nearest")[:, None]
    k = np.linspace(0, 1, colw, dtype=np.float32)[None, :, None]
    d = np.linalg.norm(q - (side(q[:, 3:3 + e]) * (1 - k) + side(q[:, -3 - e:-3]) * k), axis=2)

    def clean(m):
        m = np.pad(m, 8, mode="edge")  # so a figure cut by an edge still measures as touching it
        m = ndi.binary_closing(ndi.binary_opening(m, iterations=2), iterations=5)[8:-8, 8:-8]
        lb, n = ndi.label(np.pad(m, ((4, 0), (0, 0)), mode="edge"))
        if n == 0:
            return None
        area = ndi.sum(lb > 0, lb, range(1, n + 1))
        keep = [i + 1 for i in range(n) if area[i] > .02 * area.max()] if kit else [1 + int(np.argmax(area))]
        return ndi.binary_fill_holes(np.isin(lb, keep))[4:]
    strong = clean(d > 13)
    if strong is None or strong.sum() < .02 * strong.size:
        return None
    feet = int(np.percentile(np.where(strong)[0], 99.6)) - int(.13 * H)
    return clean(d > np.where(np.arange(H) < feet, 6.5, 13)[:, None])


def check_bodies(im, lab, fit, cfg, res, fails, review):
    """Both body panels: chin crop, body filling the panel, true proportions, clear edges, one floor line."""
    H = lab.shape[0]
    box = {}
    for name, (x0, _, x1, _) in cfg["body_halves"].items():
        m, colw = figure_mask(lab[:, x0:x1], bool(fit["garment"] or fit["prop"])), x1 - x0
        if m is None:
            fails.append(f"{name}: no figure found")
            continue
        ys, xs = np.where(m)
        sole, top = float(np.percentile(ys, 99.6)) / H, float(ys.min()) / H
        high = max((sole - top) * H, 1)
        width = lambda f: int(m[min(H - 1, int(f * H))].sum()) / high
        r = dict(top_frac=round(top, 4), sole_frac=round(sole, 4), left=round(float(xs.min()) / colw, 4), right=round(1 - float(xs.max()) / colw, 4),
                 fills_height=round(sole - top, 3), fills_width=round(float(xs.max() - xs.min()) / colw, 3), body_wh=round(float(xs.max() - xs.min()) / high, 4),
                 shoulder_wh=round(width(top + fit["shoulder_y_frac"] / fit["sole_frac"] * (sole - top)), 4), neck_wh=round(width(.004), 4))
        res[name], box[name] = r, (x0 + int(xs.min()), x0 + int(xs.max()))
        if eyes_in_faces(im[:int(.6 * H), x0:x1], .12) >= 2:
            fails.append(f"{name}: a face is in the body panel; the body must be cut at the chin")
        elif top > .01:
            fails.append(f"{name}: the figure starts {top:.0%} down the panel; the body must be cut at the chin by the top edge")
        elif r["shoulder_wh"] < .78 * fit["shoulder_wh"]:
            fails.append(f"{name}: too narrow at shoulder height; a head or long neck is in the panel, or the body was slimmed")
        if sole > .994:
            fails.append(f"{name}: the shoes are cut by the bottom edge")
        elif sole < .90:
            fails.append(f"{name}: the body stops at {sole:.0%} of the height; it must fill the panel down to the shoes at the bottom")
        elif sole < .93:
            review.append(f"{name}: the shoes stand at {sole:.0%} of the height, a little high")
        planned = fit["outline_wh"] * fit["sole_frac"] * H0 / fit["body_panel_px"]
        if r["fills_width"] < .80 * planned:
            review.append(f"{name}: the body covers {r['fills_width']:.0%} of its panel's width, guide {planned:.0%}")
        if r["body_wh"] < .92 * fit["body_wh"]:
            fails.append(f"{name}: figure {1 - r['body_wh'] / fit['body_wh']:.0%} slimmer than this body (stretched toward average adult proportions)")
        elif r["body_wh"] > 1.35 * max(fit["body_wh"], fit["outline_wh"]):
            review.append(f"{name}: outline {r['body_wh'] / max(fit['body_wh'], fit['outline_wh']) - 1:.0%} wider than planned; confirm it is clothing")
        if min(r["left"], r["right"]) < .006:
            fails.append(f"{name}: clothing, a hand or a prop is cut by the panel edge")
        elif min(r["left"], r["right"]) < .015:
            review.append(f"{name}: very close to the panel edge")
    if len(box) == 2:
        if abs(res["front"]["sole_frac"] - res["rear"]["sole_frac"]) > .02:
            review.append("front and rear soles are not on one floor line")
        res["centre_gap_px"] = box["rear"][0] - box["front"][1]
        if res["centre_gap_px"] < 8:
            fails.append("front and rear figures touch")


def check_closeups(im, lab, cfg, res, fails, review):
    """Every close-up: the right side of the head for its panel, with the crown or headpiece inside it."""
    for name, (x0, y0, x1, y1) in cfg["portraits"].items():
        q, w = lab[y0:y1, x0:x1], x1 - x0
        eyes, e = eyes_in_faces(im[y0:y1, x0:x1], .25), max(6, w // 40)
        band = q[2 + (y0 > 0) * 6:][:max(4, len(q) // 150)]
        wall = np.median(np.concatenate([band[:, 4:4 + e], band[:, -4 - e:-4]], 1).reshape(-1, 3), 0)
        cover = float(((np.linalg.norm(band - wall, axis=2) > 13).mean(0) > .5)[int(.1 * w):int(.9 * w)].mean())
        res[name] = dict(eyes_found=eyes, top_edge_covered=round(cover, 3))
        if name == "rear_head":
            if eyes >= 2:
                fails.append("rear_head: a face is visible; this panel must show the back of the head")
            elif eyes == 1:
                review.append("rear_head: possible facial feature; confirm the head faces straight away")
        elif eyes < (2 if name == "center" else 1):
            review.append(f"{name}: no clear face found; confirm the view")
        if cover > .06:
            review.append(f"{name}: hair or headwear reaches the top of the panel; confirm nothing is cut")


def check_fit(sheet_path, fit_path, out_path=None):
    fit = json.loads(Path(fit_path).read_text(encoding="utf-8"))
    im = cv2.imread(str(sheet_path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"cannot read sheet: {sheet_path}")
    if im.shape[0] > 1700:  # proportions do not need 4K
        im = cv2.resize(im, (round(im.shape[1] * H0 / im.shape[0]), H0), interpolation=cv2.INTER_AREA)
    H, W = im.shape[:2]
    j = measure_joins(im, fit["layout"], fit)
    cfg, lab = scale_layout(fit["layout"], W, H, j["joins"]), to_lab(im)
    res, fails, review = {"measured_at": [W, H], "joins": j["joins"], "join_offsets_px": j["offsets_px"]}, [], []
    for k in ("body_join_x", "right_join_x", "right_split_y"):
        if j["found"].get(k) is False:
            review.append(f"no clear panel edge found for {k}; confirm all {len(cfg['rear_panels'])} panels are there")
    faces = (W - cfg["body_join_x"]) / (FACES[fit["layout"]] * H / H0)
    res["faces_width_vs_official"] = round(faces, 3)
    if faces < .93:
        fails.append(f"the face panels are only {faces:.0%} of their official width; faces must not be narrowed to make room for a body")
    check_bodies(im, lab, fit, cfg, res, fails, review)
    check_closeups(im, lab, cfg, res, fails, review)
    mid, L = cfg["bisector_x"], lab[..., 0]
    w, band = max(8, mid // 40), slice(int(.02 * H), int(.30 * H))
    res["wall_step_L"] = round(float(max(abs(np.median(L[band, x - 2 * w:x - w // 2]) - np.median(L[band, x + w // 2:x + 2 * w])) for x in range(mid - w, mid + w + 1, 4))), 2)
    if res["wall_step_L"] > 1.5:
        review.append(f"visible wall-tone line between front and rear ({res['wall_step_L']} L)")
    res.update(verdict="FAIL" if fails else "REVIEW" if review else "PASS", fails=fails, review=review)
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=1, default=int), encoding="utf-8")
    return res
