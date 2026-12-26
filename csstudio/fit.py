"""Body-fit guides and checks for character sheets.

Three rules for every person. The two left panels are filled by the body: the top edge of the image cuts at the chin and the shoes stand just above the
bottom edge, never smaller, never with a head. A body that does not fit the official 16:9 sheet gets a 21:9 sheet, the only wider shape the image engines
return. And a face is never narrowed or widened: the close-ups keep at least official size, the spare width of a 21:9 sheet goes to the bodies first, and a
real face photo can be placed in the guide so its proportions are fixed before anything is generated.

fit-measure  reads the real proportions from a body photo, cut-out or older sheet (figure.py)
fit-guide    draws the guide from those, or from a preset, and writes the prompt clauses that belong to it
fit-check    measures a returned sheet against it, panel by panel, face width included
Geometry is in reference pixels, 1590 tall; a 16:9 sheet is 2828 wide and a 21:9 sheet 3710. Body numbers are fractions of standing height."""
import json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator as P
from .joins import measure_joins
from .landmarks import eyes_in_faces
from .faces import FACE_FAIL, FACE_REVIEW, TURNED, face_points, face_stretch, pack_face, unpack_face
from .figure import figure_mask, reference_mask
from .wallfix import line_size, wall_line
from .layouts import FACES, H0, LAYOUTS, W0, WIDE, scale_layout, to_lab

Q = 2                                                            # working supersample
SOLE = 0.965                                                     # sole line
SIDE, TIGHT = 0.07, 0.03                                         # clear wall each side of the widest point: aimed for, and the least allowed
FILL, FACE_GROWTH = 0.74, 1.12                                   # 21:9 only: least share of its panel a body covers, and how far close-ups may outgrow their official width
FACE_SIZE, FACE_Y = 323.0, 0.515                                 # frontal close-up: sqrt(eye distance x eye-to-mouth) in px, and the height of the middle of the face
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
    "teen_13_17": dict(y=[.150, .186, .262, .386, .525, .728, .946], arm=[.380, .500, .614], hw=[.030, .106, .107, .074, .086],
                       arm_x=[.103, .111, .113], arm_g=[1.00, 1.00, 1.04], leg_x=[.047, .045, .046], leg_g=[1.03, .98, .95]),
    "adult_tall": dict(y=[.120, .158, .240, .372, .520, .728, .942], arm=[.368, .490, .604], hw=[.0275, .098, .099, .067, .080],
                       arm_x=[.094, .101, .103], arm_g=[.94, .94, .95], leg_x=[.0435, .043, .0435], leg_g=[.95, .94, .95]),
    "adult_muscular": dict(y=[.138, .174, .258, .382, .528, .728, .946], arm=[.376, .496, .608], hw=[.044, .142, .146, .098, .106],
                           arm_x=[.158, .172, .176], arm_g=[1.45, 1.30, 1.18], leg_x=[.057, .053, .053], leg_g=[1.38, 1.20, 1.06]),
    "adult_very_large": dict(y=[.148, .186, .268, .392, .550, .735, .952], arm=[.384, .502, .608], hw=[.054, .158, .176, .190, .192],
                             arm_x=[.196, .212, .216], arm_g=[1.95, 1.60, 1.38], leg_x=[.090, .076, .067], leg_g=[2.45, 1.90, 1.32]),
    "fantasy_dwarf": dict(y=[.212, .242, .340, .512, .655, .802, .945], arm=[.444, .562, .660], hw=[.058, .170, .174, .136, .142],
                          arm_x=[.166, .178, .182], arm_g=[1.95, 1.80, 1.70], leg_x=[.078, .076, .075], leg_g=[2.15, 1.95, 1.70]),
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
    "teen_13_17": "the body of a real teenager, slim and still growing, with narrow shoulders and long light limbs",
    "adult_tall": "a very tall, long-limbed adult with a long torso and long legs",
    "adult_muscular": "a powerfully muscled adult with a thick neck, wide shoulders, a deep chest, a trim waist and strong thighs",
    "adult_very_large": "a very large, heavy adult with a wide soft torso, a full belly and hips, thick arms and very thick thighs",
    "fantasy_dwarf": "a stocky, barrel-chested dwarf warrior with a massive neck, very wide shoulders, a thick torso, short powerful arms and legs, clearly a mature adult",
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


def as_list(v):
    return [] if not v else [dict(v)] if isinstance(v, dict) else [dict(x) for x in v]


def garment_cut(g):
    """jacket: widest at the sleeves, drawn in at the hem. straight: falls from the shoulders. flare: widest at the hem."""
    if g.get("cut") in ("jacket", "straight", "flare"):
        return g["cut"]
    name, top = str(g.get("name", "")).lower(), g.get("top", "shoulder")
    if top != "shoulder" or any(w in name for w in ("cape", "cloak", "skirt", "gown", "lehenga", "veil", "poncho", "dress", "anarkali", "shawl")):
        return "flare"
    return "jacket" if float(g.get("hem", .97)) <= .66 else "straight"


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
        cut, t = garment_cut(g), np.linspace(0, 1, 12)
        ys = lv + (hem - lv) * t
        if cut == "jacket":
            hs = P([0, .16, .55, .85, 1], [min(h0, half), max(min(h0, half), .90 * half), half, .96 * half, float(g.get("hem_half", .88 * half))])(t)
        elif cut == "straight":
            hs = P([0, .10, .40, 1], [min(h0, half), max(min(h0, half), .88 * half), .95 * half, half])(t)
        else:
            hs = h0 + (half - h0) * t ** 1.2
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


def _plain(photo):
    h, w = photo.shape[:2]
    k = max(4, w // 25)
    c = np.concatenate([photo[:h // 4, :k, :3].reshape(-1, 3), photo[:h // 4, -k:, :3].reshape(-1, 3)]).astype(np.float32)
    return bool(np.abs(c - np.median(c, 0)).mean() < 9)


def _wall_of(photo):
    """Colour behind the head, or the studio grey when that background is busy."""
    h, w = photo.shape[:2]
    k = max(4, w // 25)
    c = np.concatenate([photo[:h // 4, :k, :3].reshape(-1, 3), photo[:h // 4, -k:, :3].reshape(-1, 3)]).astype(np.float32)
    return np.median(c, 0) if _plain(photo) else np.float32([133, 130, 128])


def carry_wall(pic, left, right, bottom):
    """Continue a studio photo's own wall and floor past its edges as a smooth tone with matching grain, so nothing in it can be copied as a streak."""
    h, w = pic.shape[:2]
    k, p = max(4, w // 60), pic[..., :3].astype(np.float32)
    out = np.zeros((h + bottom, w + left + right, 3), np.float32)
    grain = float(np.clip(np.std(p[:, :k] - cv2.GaussianBlur(p[:, :k], (0, 0), 1.5)), .3, 3))
    smooth = lambda v: cv2.GaussianBlur(v[:, None], (1, 0), sigmaX=.1, sigmaY=max(2, h / 50), borderType=cv2.BORDER_REPLICATE)[:, 0] if len(v) > 8 else v
    L, R = smooth(np.median(p[:, :k], 1)), smooth(np.median(p[:, -k:], 1))
    out[:h, :left], out[:h, left + w:], out[:h, left:left + w] = L[:, None], R[:, None], p
    for i in range(k):  # ease the photo into the carried tone
        t = (i + 1) / (k + 1)
        out[:h, left + i] = L * (1 - t) + out[:h, left + i] * t
        out[:h, left + w - 1 - i] = R * (1 - t) + out[:h, left + w - 1 - i] * t
    if bottom:
        last = cv2.GaussianBlur(np.median(out[h - k:h], 0)[None], (0, 1), sigmaX=w / 25, sigmaY=.1, borderType=cv2.BORDER_REPLICATE)[0]
        out[h:] = last[None]
    out += np.random.default_rng(0).normal(0, grain, out.shape[:2])[..., None]
    out[:h, left + k:left + w - k] = p[:, k:w - k]
    return np.clip(out, 0, 255).astype(np.uint8)


def _lay(out, rect, photo, M, wall, mask=None, feather=5.0):
    """Warp a photo into one panel of the canvas (all in canvas pixels) over that panel's wall colour."""
    x0, y0, x1, y1 = rect
    s = float(np.hypot(M[0, 0], M[1, 0]))
    if s < .7:  # shrink cleanly first
        f = max(s, .05)
        photo = cv2.resize(photo, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        mask = None if mask is None else cv2.resize(mask, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_AREA)
        M = M @ np.float64([[1 / f, 0, 0], [0, 1 / f, 0], [0, 0, 1]])
    T = (np.float64([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ M)[:2]
    size = (x1 - x0, y1 - y0)
    pic = cv2.warpAffine(photo[..., :3], T, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    a = np.ones(photo.shape[:2], np.float32) if mask is None else mask.astype(np.float32)
    if photo.shape[2] == 4:
        a = a * photo[..., 3].astype(np.float32) / 255
    a = cv2.warpAffine(a, T, size, flags=cv2.INTER_LINEAR, borderValue=0)
    a = np.clip(cv2.GaussianBlur(a, (0, 0), feather, borderType=cv2.BORDER_REPLICATE) * 2 - 1, 0, 1)[..., None]
    out[y0:y1, x0:x1] = np.clip(pic * a + np.float32(wall) * (1 - a), 0, 255).astype(np.uint8)


def place_face(out, panel, path):
    """The real face, in the centre panel, at official head size and its own proportions (one scale for width and height)."""
    photo = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if photo is None:
        raise FileNotFoundError(f"cannot read face reference: {path}")
    if photo.ndim == 2:
        photo = cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
    bgr = photo[..., :3].copy()
    f = face_points(bgr)
    if f is None:
        raise ValueError("no face found in the face reference: use a clearer, larger front photo")
    notes, wall, h = [], _wall_of(photo), photo.shape[0]
    if f["ipd"] < 45:
        notes.append("the face reference is small; a larger photo holds the likeness better")
    turned = abs(f["turn"]) > TURNED
    if turned:
        notes.append("the face reference is turned: it gives identity, and the prompt asks for the head straight-on; its proportions cannot be measured")
    p = f["points"]
    c = p[[0, 1, 3, 4]].mean(0)
    diff = np.linalg.norm(to_lab(bgr) - to_lab(np.uint8([[wall]]))[0, 0], axis=2) > 14 if photo.shape[2] == 3 else photo[..., 3] > 127
    x, y, w, _ = f["box"]
    col = diff[:, int(max(0, x)):int(x + w)]
    rows = np.where(col.mean(1) > .12)[0]
    crown = int(rows[0]) if len(rows) else int(max(0, y - .4 * w))
    cut = crown <= max(2, .004 * h)
    if cut:
        notes.append("the top of the hair or headwear is cut in the face reference; the prompt asks for it whole")
    cy = (panel[1] + panel[3]) / 2 + (FACE_Y - .5) * H0
    s = FACE_SIZE / f["size"]
    clear = .012 * H0
    lift = cy + (crown - c[1]) * s
    if lift < clear:  # tall hair or a headpiece: lower the face a little, then make the whole head smaller, never narrower
        down = min(clear - lift, .035 * H0)
        cy += down
        s = min(s, max(.55 * s, (cy - clear) / max(1.0, c[1] - crown)))
    # engines copy filler literally, so make the photo itself cover the panel: lower it a little, then enlarge the whole head a little
    W2, base = (panel[2] - panel[0]) / 2, panel[3]
    under = base - (cy + (h - c[1]) * s)
    if under > 0:
        cy += min(under, .07 * H0)
    grow = max((base - cy) / max(1.0, (h - c[1]) * s), W2 / max(1.0, min(c[0], photo.shape[1] - c[0]) * s), 1.0)
    s *= max(1.0, min(grow, 1.12, (cy - clear) / max(1.0, (c[1] - crown) * s)))
    gap = base - (cy + (h - c[1]) * s) > 3
    side = W2 - min(c[0], photo.shape[1] - c[0]) * s > 1
    if side and photo.shape[2] == 3 and _plain(photo):  # a strip of wall and shoulder at the sides: mirror it, no smear
        px = photo.shape[1] // 2
        photo, c = cv2.copyMakeBorder(photo, 0, 0, px, px, cv2.BORDER_REFLECT_101), c + [px, 0]
    if gap:
        notes.append("the face reference ends above the panel's bottom edge; the prompt asks for the missing neck and shoulders")
    t = np.radians(-f["tilt_deg"] if abs(f["tilt_deg"]) < 12 else 0)
    k = s * Q
    R = np.float64([[k * np.cos(t), -k * np.sin(t), 0], [k * np.sin(t), k * np.cos(t), 0], [0, 0, 1]])
    at = R[:2, :2] @ c
    R[0, 2], R[1, 2] = (panel[0] + panel[2]) / 2 * Q - at[0], cy * Q - at[1]
    _lay(out, [panel[0] * Q + 3, panel[1] * Q, panel[2] * Q - 3, panel[3] * Q], photo, R, wall)
    if gap:  # blank paper, like every other part still to be drawn
        out[int((cy + (h - c[1]) * s) * Q) - 4:panel[3] * Q, panel[0] * Q + 3:panel[2] * Q - 3] = load_art(ART["3view"])[800, 8]
    return dict(turned=turned, notes=notes, crown_cut=cut, gap=gap, ref=pack_face(bgr))


def place_view(out, panel, path):
    """Any other head photo (turned view, back of the head): whole, at its own proportions, standing on the panel's bottom edge."""
    photo = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if photo is None:
        raise FileNotFoundError(f"cannot read reference: {path}")
    w, h = panel[2] - panel[0], panel[3] - panel[1]
    k = max(h / photo.shape[0], min(w / photo.shape[1], 1.12 * h / photo.shape[0])) * Q
    M = np.float64([[k, 0, (panel[0] + panel[2]) / 2 * Q - k * photo.shape[1] / 2], [0, k, panel[3] * Q - k * photo.shape[0]], [0, 0, 1]])
    _lay(out, [panel[0] * Q + 3, panel[1] * Q + 3, panel[2] * Q - 3, panel[3] * Q], photo, M, _wall_of(photo))


def trace_mask(view, cx, w, mirror=False):
    """Outline measured from a body reference -> mask of one body column, chin on the top edge and soles on the floor line."""
    K, m = SOLE * H0 * Q, np.zeros((H0 * Q, w), np.uint8)
    for hole in (False, True):
        for s in view["shapes"]:
            if s["hole"] == hole:
                pts = np.float32(s["pts"]) * [-1 if mirror else 1, 1] * K + [cx * Q, 0]
                cv2.fillPoly(m, [np.int32(np.round(pts))], 0 if hole else 1)
    return m.astype(np.float32)


def geometry_text(layout, cfg, guide, seed=None):
    """Tells the engine what the guide is. Goes into the prompt as it stands. Positions are shares of the image, so they hold at 2K and 4K."""
    mid, bx, cx, sy, W = cfg["bisector_x"], cfg["body_join_x"], cfg["right_join_x"], cfg["right_split_y"], cfg["width"]
    X = lambda v: f"{100 * v / W:.1f}%".replace(".0%", "%")
    seed = seed or {}
    t = (f"{guide} is the complete layout of this one image ({cfg['geometry_id']}). "
         f"The two left panels hold only bodies, cut at the chin by the top edge of the image: the front body fills the width from 0% to {X(mid)} and the back of the same body fills {X(mid)} to {X(bx)}, both from the top edge down to the shoes at the bottom. "
         "They stand side by side on one continuous floor against one continuous wall, with no line or change of tone between them. ")
    if cx is None:
        t += f"On the right, one straight-on frontal close-up, {X(bx)} to 100% of the width, whole crown to neckline, both ears in frame. No three-quarter portraits or extra views. "
    else:
        half = f"{100 * sy / H0:.0f}%"
        t += (f"Straight-on frontal close-up in the centre, {X(bx)} to {X(cx)} of the width, whole crown to neckline. "
              f"Right column, {X(cx)} to 100% of the width: in the upper half, down to {half} of the height, the head turned 20–30° toward screen-left, both eyes visible. In the lower half: ")
        t += ("medium close-up. Directly behind at 180°, eye-level angle, camera at the subject's eye height, neutral perspective. Centre the back of the head over level "
              "shoulders. Show the whole crown or headpiece, back hair and upper back; no face or profile. " if "rear_head" in cfg["portraits"] else
              "the opposite real turn, 20–30° toward screen-right, both eyes visible. ")
    if seed.get("face"):
        t += "The photograph already in the centre panel is this person: it supplies the exact facial identity, bone structure, features, marks, skin tone and hair"
        t += (", but the head in it is turned; show it straight-on at its natural width. " if seed["face"]["turned"] else
              ", and it already has the right size, place and natural proportions. Keep that face exactly as wide and as tall as it is there. ")
        t += "Complete the " + ("whole crown, " if seed["face"]["crown_cut"] else "") + "neck and shoulders to the panel edges. "
        if seed["face"]["gap"]:
            t += "The blank band under that photograph must become the rest of this person's neck, shoulders and clothing. "
    if seed.get("bodies") == "both":
        t += "The photographs already in the two left panels are this person's own body and clothes: keep their proportions, outline, garments and every item exactly on the side where it is. "
    elif seed.get("bodies") == "front":
        t += "The photograph already in the front body panel is this person's own body and clothes: keep its proportions, outline, garments and every item on the side where it is, and show the same clothes from behind in the back view. "
    if seed.get("views"):
        t += f"The photograph in the {' and the '.join(seed['views'])} supplies that view of the same head. "
    t += ("Everything drawn as line art sets placement only and must become photograph, all panels in the same light on the same wall. " if seed.get("face") or seed.get("bodies") else "It sets placement only. ")
    return t + "Remove all guide lines, outlines and dividers."


def framing_text(at, body, identity, garments, props, headwear, veil, seeded_face=False):
    """The A0-B clause for this guide, with its measured levels filled in."""
    pct = lambda k: f"{round(100 * at[k])}%"
    t = ("Strict neck-down crop at the top edge across both left body views: the top edge of the image cuts straight across just under the chin, so each view starts at the bare neck and collar, with zero head, "
         "beard, mouth, hair crown or ears entering frame; long hair appears only where it falls below that line. Each body fills its whole panel from that top edge to the bottom edge, the shoes standing just above the bottom of the image, "
         f"with a clear strip of wall beside every sleeve and hand, so nothing is cut by a panel edge. Both follow the guide's exact body proportions: {body}. ")
    if "knee" in at:
        t += f"Shoulders at about {pct('shoulder')} of the image height, fingertips at {pct('fingertip')}, knees at {pct('knee')}, soles on one shared floor line at {pct('sole')}. "
    else:
        t += f"Soles, or whatever the person rests on, on one shared floor line at {pct('sole')} of the image height. "
    t += ("Same scale in both views, a clear strip of the same wall between them. Never lengthen, slim or widen the body. The two views are opposite sides of one person: "
          "whatever is on the viewer's left in the front view is on the viewer's right from behind. ")
    for g in garments:
        name = g.get("name", "veil" if g.get("top") == "crown" else "outer garment")
        if g.get("top") == "crown":
            t += (f"In the front body view the {name} shows only behind the body, falling down both sides to the floor. In the back body view it hangs between the camera and the body: it falls straight and loose from the top edge of "
                  f"the image over the shoulders, covers the back, hips and legs, and its hem lies flat on the floor around the heels, whole inside its own panel. How the {name} sits on the head is seen only in the close-ups; "
                  "from directly behind it covers the hair. ")
        elif garment_cut(g) == "jacket":
            t += f"The {name} is widest at the shoulders and sleeves and draws in at its hem, inside the outline drawn in the guide. "
        else:
            t += f"The {name} hangs close and natural, inside the outline drawn in the guide, its whole hem visible. "
    for prop in props:
        hand = "right" if prop["side"] == "viewer_left" else "left"
        near, far = ("left", "right") if prop["side"] == "viewer_left" else ("right", "left")
        held = prop.get("held", f"held upright and close to the body in the {hand} hand")
        t += f"The {prop.get('name', 'prop')} is {held}, on the viewer's {near} in the front view and the viewer's {far} from behind"
        t += "; it runs up out of the top edge of the image, exactly like the head. " if prop["cut"] else ", whole from top to bottom. "
    if headwear:
        t += f"The {headwear.get('name', 'headpiece')} is seen only in the close-ups, whole in each, with clear wall above it. "
    if garments or props or headwear:
        t += "The guide's outlines for clothing, headwear and props mark their reach only. "
    t += "Every head keeps its natural width, with plain wall on both sides of it: never narrow, widen or stretch a face to fill its panel. "
    return t + ("" if seeded_face else f"The guide's close-ups set position and size only; facial proportions come from {identity}.")


def build_fit_guide(preset, out_path, report_path, layout, garment=None, prop=None, headwear=None, overrides=None,
                    height=2160, mask_out=None, body=None, identity="@Image1", face=None, body_ref=None, wear="keep", upper=None, lower=None, rear_head=None):
    """layout: the one the user chose; its panels never change. Only the two body panels, and with them the sheet, get as wide as this body needs.
    face: identity photo to place in the centre panel. body_ref: report of fit-measure; wear=keep places its photos, wear=change draws only its outline."""
    if not preset and not body_ref:
        raise ValueError("give --preset, or --body-ref with the report of fit-measure")
    p = {k: list(v) for k, v in PRESETS[preset or "adult_average"].items()}
    for k, v in (overrides or {}).items():
        if k not in p or len(v) != len(p[k]):
            raise ValueError(f"override {k}: expected {len(p.get(k, []))} numbers")
        p[k] = [float(x) for x in v]
    if any(b <= a for a, b in zip(p["y"], p["y"][1:])) or not 0 < p["y"][0] < .5 or p["y"][-1] >= 1 or any(b <= a for a, b in zip([p["y"][2]] + p["arm"], p["arm"])):
        raise ValueError("--set: y runs down the body (chin, shoulder, armpit, waist, crotch, knee, ankle) and arm runs down from the armpit, each number larger than the one before")
    garments, props = as_list(garment), as_list(prop)
    ref = json.loads(Path(body_ref).read_text(encoding="utf-8")) if isinstance(body_ref, (str, Path)) else body_ref
    chin = p["y"][0]
    S = SOLE * H0 / (1 - chin)  # always: chin at the top edge, soles on the floor line
    veil = any(g.get("top") == "crown" for g in garments)
    if headwear:
        headwear = dict(rise=.25, half=.45) | headwear
        if not (0 <= headwear["rise"] <= 1.2 and .3 <= headwear["half"] <= 1.2):
            raise ValueError("headwear rise and half are fractions of head height: rise 0-1.2, half 0.3-1.2")
    for i, q in enumerate(props):
        q = props[i] = dict(side="viewer_left", bottom=0.0, half=.02) | q
        if q["side"] not in ("viewer_left", "viewer_right"):
            raise ValueError("prop side must be viewer_left or viewer_right, as seen in the front view")
        q.setdefault("x", p["arm_x"][2] + (0 if q["half"] <= .04 else q["half"] + .01))
        q["cut"] = bool(q["top"] > 1 - chin)  # taller than the chin: it leaves through the top edge

    # how far this body, its garments and props reach on each side of the body axis, in px at full height
    official = LAYOUTS[layout]
    most = (WIDE - FACES[layout]) // 2                          # widest body panel, on a 21:9 sheet
    room = most * (1 - 2 * TIGHT) / 2                           # and the half-width that fits in it
    tucked, ask = {}, []
    if ref:
        K, f = SOLE * H0, ref["views"]["front"]
        r = ref["views"].get("rear") or dict(f, left=f["right"], right=f["left"], mirrored=True)
        left, right = max(f["left"], r["right"]) * K, max(f["right"], r["left"]) * K
        bare = (left + right) / 2
    else:
        xs = np.where((draw_body(True, p, 1500, 1400)[0] > .5).any(0))[0]
        bare = left = right = (xs.max() - xs.min()) / Q / 1500 / 2 * S
    if 2 * room < left + right <= .97 * most:
        room = (left + right) / 2  # fits, with less wall beside it than aimed for
    if left + right > 2 * room:
        ask.append(f"this body needs {(left + right) / (1 - 2 * TIGHT):.0f} px per body panel at full height and {layout} can give {most}: " + ("use 3view" if layout != "3view" else "narrow the pose or drop the widest item"))
    halves = []
    for g in garments:
        want, fits = float(g["half"]) * S, max(room, bare)
        if want > fits:
            tucked[g.get("name", "garment") + "_half" if len(garments) > 1 else "garment_half"] = [round(want / S, 3), round(fits / S, 3)]
            if fits < .78 * want:
                ask.append(f"the {g.get('name', 'garment')} spreads {2 * want / S:.2f} of standing height and {2 * fits / S:.2f} fits: accept it drawn closer, or give it its own garment sheet")
            want = fits
        halves.append(want / S)
        left, right = max(left, want), max(right, want)
    body_side = {"viewer_left": left, "viewer_right": right}
    for q in sorted(props, key=lambda v: -v["half"]):
        on_left = q["side"] == "viewer_left"
        reach, other = (q["x"] + q["half"] + .004) * S, right if on_left else left
        limit = max(2 * room - other, body_side[q["side"]])
        if reach > limit:
            tucked["prop_x" if len(props) == 1 else q.get("name", "prop") + "_x"] = [round(q["x"], 3), round(float(limit / S - q["half"] - .004), 3)]
            q["x"], reach = round(float(limit / S - q["half"] - .004), 3), limit
            if q["x"] < q["half"]:
                ask.append(f"the {q.get('name', 'prop')} would hide the middle of the costume: give it its own prop sheet, or accept it held in front")
        left, right = (max(left, reach), right) if on_left else (left, max(right, reach))
    need = left + right
    wide = need > official["bisector_x"] * (1 - 2 * TIGHT)
    if wide:  # 21:9 is the only wider shape the engines return; its spare width goes to the bodies first, so close-ups stay near official shape
        roomy = min((WIDE - FACE_GROWTH * FACES[layout]) / 2, need / FILL)
        Wc, col = WIDE, int(round(min(max(need / (1 - 2 * SIDE), roomy), most)))
    else:
        Wc, col = W0, official["bisector_x"]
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
    seed, notes = {}, []
    if face:
        seed["face"] = place_face(out, cfg["portraits"]["center"], face)
        notes += seed["face"]["notes"]
    for name, path, words in (("upper", upper, "upper right panel"), ("lower", lower, "lower right panel"), ("rear_head", rear_head, "lower right panel")):
        if path:
            if name not in cfg["portraits"]:
                raise ValueError(f"{layout} has no {name} panel")
            place_view(out, cfg["portraits"][name], path)
            seed.setdefault("views", []).append(words)
    full_mask, ext = np.zeros((H0 * Q, Wc * Q), np.uint8), []
    shapes = [garment_shape(p, g, h) for g, h in zip(garments, halves)]
    floor_y = SOLE * H0
    Y = lambda v: floor_y - (1 - v) * S
    for i, view in enumerate(("front", "rear")):
        flip = 1 if i == 0 else -1  # the rear view mirrors the sides
        cx = col / 2 + flip * (left - right) / 2
        ox, w = i * col * Q, (col - 4 * i) * Q
        if ref:
            v = ref["views"].get(view)
            shape = trace_mask(v or ref["views"]["front"], cx, col * Q, mirror=v is None)
            if v and wear == "keep":
                pic = cv2.imread(v["crop"], cv2.IMREAD_UNCHANGED)
                if pic is None:
                    raise FileNotFoundError(f"cannot read {v['crop']}: run fit-measure again in this sandbox")
                k = SOLE * H0 * Q / v["crop_high_px"]
                M = np.float64([[k, 0, cx * Q - k * v["crop_axis_px"]], [0, k, 0], [0, 0, 1]])
                plain = v["background"] == "plain wall"
                mk = None if plain or pic.shape[2] == 4 else reference_mask(pic)[0].astype(np.float32)
                if plain:  # carry the reference's own wall and floor on to the panel edges
                    pad = int(col * Q / k)
                    pic = carry_wall(pic, pad, pad, pad // 4)
                    M[0, 2] -= k * pad
                _lay(out, [ox, 0, ox + w, H0 * Q], pic, np.float64([[1, 0, ox], [0, 1, 0], [0, 0, 1]]) @ M, (133, 130, 128), mk, 2.0)
                solid = (shape[:, :w] > .5).astype(np.uint8)
                seed["bodies"] = "both" if i else "front"
            else:  # an outline marks reach, so folds and mask noise are smoothed away
                e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13 * Q, 13 * Q))
                pad = cv2.copyMakeBorder(shape, 40 * Q, 0, 0, 0, cv2.BORDER_REPLICATE)
                pad = cv2.morphologyEx(cv2.morphologyEx(pad, cv2.MORPH_CLOSE, e), cv2.MORPH_OPEN, e)
                shape = (cv2.GaussianBlur(pad, (0, 0), 7 * Q) > .5).astype(np.float32)[40 * Q:]
                solid = silhouette_line(out, shape[:, :w], ox, [100, 88, 76], 7)
        else:
            shape, detail = draw_body(i == 0, p, S, col, cx)
            fa = np.clip(cv2.GaussianBlur(detail[:, :w], (0, 0), 1.0), 0, 1)[..., None]
            roi = out[:, ox:ox + w].astype(np.float32)
            out[:, ox:ox + w] = (roi * (1 - fa) + np.float32([178, 166, 152]) * fa).astype(np.uint8)
            solid = silhouette_line(out, shape[:, :w], ox, [100, 88, 76], 7)
        for gshape in shapes:
            pts = [(cx - h * S, Y(y)) for y, h in gshape] + [(cx + h * S, Y(y)) for y, h in reversed(gshape)]
            m = cv2.fillPoly(np.zeros((H0 * Q, col * Q), np.float32), [np.int32(np.round(np.array(pts) * Q))], 1.0)
            solid = np.maximum(solid, silhouette_line(out, m[:, :w], ox, CLOTH, 6))
        for q in props:
            px = cx + flip * (-1 if q["side"] == "viewer_left" else 1) * q["x"] * S
            m = np.zeros((H0 * Q, col * Q), np.float32)
            cv2.rectangle(m, (int((px - q["half"] * S) * Q), max(-9, int((floor_y - q["top"] * S) * Q))), (int((px + q["half"] * S) * Q), int((floor_y - q["bottom"] * S) * Q)), 1.0, -1)
            solid = np.maximum(solid, silhouette_line(out, m[:, :w], ox, PROP, 6, 60))
        full_mask[:, ox:ox + w] = solid
        ys, xs = np.where(solid)
        ext.append((xs.max() - xs.min()) / Q)
    if ref:
        at = dict(sole=SOLE)
        plan = dict(body_wh=round(.96 * min(v["outline_wh"] for v in ref["views"].values()), 4), neck_wh=f["widths"]["0.01"], shoulder_wh=round(.95 * f["widths"]["0.11"], 4), shoulder_y_frac=round(.11 * SOLE, 4))
        body = body or (BODY[preset] if preset else "exactly the build, limb lengths and stance of the body reference")
        notes += ref.get("warnings", [])
    else:
        at = dict(shoulder=Y(p["y"][1]) / H0, fingertip=Y(p["arm"][2]) / H0, knee=Y(p["y"][5]) / H0, sole=SOLE)
        plan = dict(body_wh=round(float(2 * bare / floor_y), 4), neck_wh=round(2 * p["hw"][0] * S / floor_y, 4), shoulder_wh=round(2 * p["hw"][1] * S / floor_y, 4), shoulder_y_frac=round(Y(p["y"][2]) / H0, 4))
        body = body or BODY[preset]
    W, H = round(height * (21 / 9 if wide else 16 / 9)), height
    first = bool(wide or seed)
    call = ("image_urls = [guide] and nothing else, aspect_ratio left out: with one image the sheet takes the guide's 21:9 shape" if wide else
            "guide FIRST in image_urls, other references after it, aspect_ratio 16:9" if seed else "guide LAST in image_urls, aspect_ratio 16:9")
    fit = dict(layout=layout, geometry_id=cfg["geometry_id"], sheet=[Wc, H0], pixels=[W, H], aspect="21:9" if wide else "16:9", call=call, body_fit_mode="edge_neck_fitted_v1",
               verdict="ASK" if ask else "TUCKED" if tucked else "OK", ask=ask, tucked=tucked, notes=notes,
               seeded=dict(face=bool(face), bodies=seed.get("bodies"), views=seed.get("views", [])),
               body_panel_px=col, official_body_panel_px=official["bisector_x"], body_fills_panel=round(float(max(ext) / col), 3), faces_vs_official=round((Wc - 2 * col) / FACES[layout], 2), joins=joins, panels={k: list(v) for k, v in cfg["rear_panels"].items()},
               preset=preset, body_ref=bool(ref), garment=garments[0] if garments else None, prop=props[0] if props else None, garments=garments, props=props, headwear=headwear, sole_frac=SOLE,
               outline_wh=round(float(ext[0] / floor_y), 4), **plan, proportions=None if ref else p, identity_ref=seed["face"]["ref"] if face and not seed["face"]["turned"] else None,
               prompt=dict(geometry=geometry_text(layout, cfg, "@Image1" if first else "The last reference", seed), framing=framing_text(at, body, identity, garments, props, headwear, veil, bool(face))))
    cv2.imwrite(str(out_path), cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA))
    if mask_out:
        cv2.imwrite(str(mask_out), cv2.resize(full_mask * 255, (W, H), interpolation=cv2.INTER_AREA))
    Path(report_path).write_text(json.dumps(fit, indent=1, ensure_ascii=False), encoding="utf-8")
    return {k: v for k, v in fit.items() if k not in ("proportions", "identity_ref")}


def check_bodies(im, lab, fit, cfg, res, fails, review):
    """Both body panels: chin crop, body filling the panel, true proportions, clear edges, one floor line."""
    H = lab.shape[0]
    box = {}
    for name, (x0, _, x1, _) in cfg["body_halves"].items():
        m, colw = figure_mask(lab[:, x0:x1], bool(fit["garment"] or fit["prop"] or fit.get("body_ref"))), x1 - x0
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
        if sole > .996 or m[-3:].mean() > .012:  # floor shadow is already out of the mask: what still reaches the edge is footwear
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


def check_face(im, cfg, fit, identity, res, fails, review):
    """Head size, and the width of the frontal face against the identity reference."""
    x0, y0, x1, y1 = cfg["portraits"]["center"]
    q = im[y0:y1, x0:x1]
    f = face_points(q)
    if f is None:
        return
    size = f["size"] / (y1 - y0)
    r = res["face"] = dict(size_vs_official=round(size * H0 / FACE_SIZE, 3), turn=round(f["turn"], 3), tilt_deg=round(f["tilt_deg"], 2))
    least = (.60, .72) if fit.get("headwear") else (.72, .82)
    if r["size_vs_official"] < least[0]:
        fails.append(f"center: the head is only {r['size_vs_official']:.0%} of its official size")
    elif not least[1] <= r["size_vs_official"] <= 1.30:
        review.append(f"center: the head is {r['size_vs_official']:.0%} of its official size")
    if abs(f["turn"]) > TURNED:
        review.append("center: the head is not straight-on")
    if abs(f["tilt_deg"]) > 4:
        review.append(f"center: the head is tilted {f['tilt_deg']:.0f} degrees")
    ref = identity if identity is not None else unpack_face(fit["identity_ref"]) if fit.get("identity_ref") else None
    if ref is None:
        r["width"] = "not measured: no identity reference"
        return
    r["width"] = s = face_stretch(ref, q)
    if s["status"] != "measured":
        review.append(f"center: face width could not be measured ({s['status']}); compare it with the reference by eye")
    elif abs(s["stretch"] - 1) >= FACE_FAIL:
        fails.append(f"center: the face is {abs(s['stretch'] - 1):.0%} {'wider' if s['stretch'] > 1 else 'thinner'} than the reference; run face-fix, or retake")
    elif abs(s["stretch"] - 1) >= FACE_REVIEW:
        review.append(f"center: the face is {abs(s['stretch'] - 1):.0%} {'wider' if s['stretch'] > 1 else 'thinner'} than the reference; face-fix corrects it")


def compare_board(im, cfg, fit, identity, path):
    """Front body beside the mirrored back body, and the reference face beside the sheet's: items on the wrong side show at once."""
    (a0, _, a1, H), (b0, _, b1, _) = cfg["body_halves"]["front"], cfg["body_halves"]["rear"]
    parts = [im[:, a0:a1], im[:, b0:b1][:, ::-1]]
    ref = identity if identity is not None else unpack_face(fit["identity_ref"]) if fit.get("identity_ref") else None
    x0, y0, x1, y1 = cfg["portraits"]["center"]
    pics = ([ref] if ref is not None else []) + [im[y0:y1, x0:x1]]
    pts = [face_points(z) for z in pics]
    if all(pts):
        for z, f in zip(pics, pts):  # both faces at the same height, each at its own width
            k, c = .20 * H / f["eye_mouth"], f["points"][[0, 1, 3, 4]].mean(0)
            parts.append(cv2.warpAffine(z, np.float32([[k, 0, .38 * H - k * c[0]], [0, k, .5 * H - k * c[1]]]), (int(.76 * H), H), borderValue=(128, 128, 128)))
    bar = np.full((H, 10, 3), 255, np.uint8)
    row = np.hstack([v for q in parts for v in (np.ascontiguousarray(q), bar)][:-1])
    cv2.imwrite(str(path), cv2.resize(row, None, fx=900 / H, fy=900 / H, interpolation=cv2.INTER_AREA))


def check_fit(sheet_path, fit_path, out_path=None, identity=None, diag=None):
    fit = json.loads(Path(fit_path).read_text(encoding="utf-8"))
    im = cv2.imread(str(sheet_path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"cannot read sheet: {sheet_path}")
    if identity is not None:
        identity = cv2.imread(str(identity), cv2.IMREAD_COLOR)
        if identity is None:
            raise FileNotFoundError("cannot read the identity reference")
    want, got = fit["sheet"][0] / fit["sheet"][1], im.shape[1] / im.shape[0]
    if abs(got / want - 1) > .035:
        res = dict(measured_at=[im.shape[1], im.shape[0]], verdict="FAIL", fails=[f"the sheet came back {got:.2f}:1 and the guide is {want:.2f}:1: every panel is stretched or cut; send the guide as the only image and leave aspect_ratio out" if want > 2 else f"the sheet came back {got:.2f}:1 and the guide is {want:.2f}:1"], review=[])
        if out_path:
            Path(out_path).write_text(json.dumps(res, indent=1), encoding="utf-8")
        return res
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
    c = cfg["portraits"]["center"]
    centre = (c[2] - c[0]) / (c[3] - c[1]) / ((fit["panels"]["center"][2] - fit["panels"]["center"][0]) / H0)
    res["center_width_vs_guide"] = round(centre, 3)
    if centre < .82:
        fails.append(f"the frontal close-up is only {centre:.0%} as wide as in the guide")
    check_bodies(im, lab, fit, cfg, res, fails, review)
    check_closeups(im, lab, cfg, res, fails, review)
    check_face(im, cfg, fit, identity, res, fails, review)
    _, d, calm, _ = wall_line(im, fit["layout"], fit)
    res["wall_line"] = round(line_size(d, calm, H), 2)
    if res["wall_line"] > 2.0:
        review.append(f"visible tone line on the wall between front and rear ({res['wall_line']}); wall-fix removes it")
    if diag:
        compare_board(im, cfg, fit, identity, diag)
    res.update(verdict="FAIL" if fails else "REVIEW" if review else "PASS", fails=fails, review=review)
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=1, default=int), encoding="utf-8")
    return res
