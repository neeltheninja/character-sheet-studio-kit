"""Studio character-sheet geometry (16:9, and 21:9 for bodies that need wider panels; native 2K & 4K) + float32 CIE Lab utilities."""
import cv2
import numpy as np

# Canonical 2K reference canvas (16:9). Exact pixel match at 2828x1590; scales proportionally to ANY 2K or 4K 16:9 size!
W0, H0 = 2828, 1590
REAR_LAYOUT = "5view-rear"
FACES = {"3view": 1414, "5view": 1756, "5view-rear": 1756}  # least width of the close-up block, its official size: a wider body takes a wider sheet, never the faces
WIDE = 3710  # 21:9, the one wider shape both image engines return and video models accept

LAYOUTS = {
    "5view": {
        "geometry_id": "f8-neck-v1",
        "right_join_x": 2252,
        "body_join_x": 1072,
        "bisector_x": 536,
        "right_split_y": 786,
        "regions": {"front": (0, 0, 536, 1590), "rear": (536, 0, 1072, 1590), "center": (1072, 0, 2252, 1590), "right": (2252, 0, 2828, 1590)},
        "portraits": {"center": (1072, 0, 2252, 1590), "upper": (2252, 0, 2828, 786), "lower": (2252, 786, 2828, 1590)},
        "body_halves": {"front": (0, 0, 536, 1590), "rear": (536, 0, 1072, 1590)},
        "skin_boxes": {
            "center_forehead": (1540, 400, 1760, 520),
            "center_cheek_L": (1460, 760, 1570, 870),
            "center_cheek_R": (1730, 760, 1840, 870),
            "upper_cheek": (2450, 260, 2560, 350),
            "lower_cheek": (2520, 1080, 2630, 1170),
        },
        "bg_boxes": {
            "bg_left_top": (15, 30, 80, 240),
            "bg_center_L": (1100, 80, 1220, 320),
            "bg_right_top": (2260, 15, 2340, 110),
        },
    },
    "3view": {
        "geometry_id": "f3-neck-v1",
        "right_join_x": None,
        "body_join_x": 1414,
        "bisector_x": 707,
        "right_split_y": None,
        "regions": {"front": (0, 0, 707, 1590), "rear": (707, 0, 1414, 1590), "center": (1414, 0, 2828, 1590)},
        "portraits": {"center": (1414, 0, 2828, 1590)},
        "body_halves": {"front": (0, 0, 707, 1590), "rear": (707, 0, 1414, 1590)},
        "skin_boxes": {
            "center_forehead": (2015, 400, 2215, 520),
            "center_cheek_L": (1925, 760, 2035, 870),
            "center_cheek_R": (2185, 760, 2295, 870),
        },
        "bg_boxes": {
            "bg_left_top": (15, 30, 80, 240),
            "bg_center_L": (1450, 80, 1590, 320),
            "bg_center_R": (2660, 80, 2800, 320),
        },
    },
}

LAYOUTS[REAR_LAYOUT] = {
    "geometry_id": "f8-neck-rear-v1",
    "right_join_x": 2252,
    "body_join_x": 1072,
    "bisector_x": 536,
    "right_split_y": 786,
    "regions": {"front": (0, 0, 536, 1590), "rear": (536, 0, 1072, 1590), "center": (1072, 0, 2252, 1590), "upper": (2252, 0, 2828, 786), "rear_head": (2252, 786, 2828, 1590)},
    "portraits": {"center": (1072, 0, 2252, 1590), "upper": (2252, 0, 2828, 786), "rear_head": (2252, 786, 2828, 1590)},
    "body_halves": {"front": (0, 0, 536, 1590), "rear": (536, 0, 1072, 1590)},
    "skin_boxes": {k: v for k, v in LAYOUTS["5view"]["skin_boxes"].items() if k != "lower_cheek"},
    "bg_boxes": dict(LAYOUTS["5view"]["bg_boxes"]),
}

REAR_PANELS = {"front": (0, 0, 536, 1590), "rear": (536, 0, 1072, 1590), **LAYOUTS[REAR_LAYOUT]["portraits"]}

WALL_FALLBACKS = {
    "bg_left_top": (10, 1390, 95, 1575),
    "bg_center_L": (1085, 20, 1185, 220),
    "bg_right_top": (2260, 15, 2340, 110),
    "bg_center_R": (2660, 20, 2810, 220),
}

def resolution_tier(W, H):
    m = max(W, H)
    if m >= 3400: return "4K"
    if m >= 1800: return "2K"
    return "1K"

def _sb(box, sx, sy, W, H):
    x0, y0, x1, y1 = box
    return (
        max(0, min(W, int(round(x0 * sx)))),
        max(0, min(H, int(round(y0 * sy)))),
        max(0, min(W, int(round(x1 * sx)))),
        max(0, min(H, int(round(y1 * sy)))),
    )

JOIN_KEYS = ("bisector_x", "body_join_x", "right_join_x", "right_split_y")

def _move_box(box, base, panels):
    """Carry a probe box from its locked panel to the same place in that panel's measured rectangle."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    rects = {**base["body_halves"], **base["portraits"]}
    key = next(k for k, (x0, y0, x1, y1) in rects.items() if x0 <= cx < x1 and y0 <= cy < y1)
    (a0, b0, a1, b1), (x0, y0, x1, y1) = rects[key], panels[key]
    fx, fy = (x1 - x0) / (a1 - a0), (y1 - y0) / (b1 - b0)
    return (int(round(x0 + (box[0] - a0) * fx)), int(round(y0 + (box[1] - b0) * fy)), int(round(x0 + (box[2] - a0) * fx)), int(round(y0 + (box[3] - b0) * fy)))

def scale_layout(layout, W, H, joins=None):
    """Panel and probe geometry at any 2K or 4K size (identity at 2828x1590). Every sheet is 1590 reference pixels tall; on a sheet wider
    than 16:9 the panel edges depend on the person, so pass joins; without them the close-ups are taken at official size at the right edge.
    joins: panel edges of this person's guide, or measured on this anchor by `csstudio baseline`; they replace the positions above."""
    ar = W / max(1.0, float(H))
    if not (1.60 <= ar <= 2.45):
        raise ValueError(f"Character sheet must be landscape, 16:9 to 21:9, got {W}x{H} (ar={ar:.3f})")
    base = LAYOUTS[layout]
    if (W, H) == (W0, H0) and not joins:
        out = dict(base)
        out["width"] = W; out["height"] = H; out["scale"] = 1.0
        out["resolution_tier"] = "2K"
        out["wall_fallbacks"] = dict(base.get("wall_fallbacks", WALL_FALLBACKS))
        out["rear_panels"] = {**base["body_halves"], **base["portraits"]}
        return out
    sx, sy = W / float(W0), H / float(H0)
    at = {k: None if base[k] is None else int(round(base[k] * (sy if k == "right_split_y" else sx))) for k in JOIN_KEYS}
    if ar > 1.85:
        bx = W - int(round(FACES[layout] * sy))
        at.update(bisector_x=bx // 2, body_join_x=bx, right_join_x=None if base["right_join_x"] is None else W - int(round((W0 - base["right_join_x"]) * sy)))
    for k, v in (joins or {}).items():
        if at.get(k) is not None and v is not None:
            at[k] = int(v)
    mid, bx, cx1, rsy = (at[k] for k in JOIN_KEYS)
    halves = {"front": (0, 0, mid, H), "rear": (mid, 0, bx, H)}
    if cx1 is None:
        portraits = {"center": (bx, 0, W, H)}
        regions = {**halves, **portraits}
    else:
        last = "rear_head" if layout == REAR_LAYOUT else "lower"
        portraits = {"center": (bx, 0, cx1, H), "upper": (cx1, 0, W, rsy), last: (cx1, rsy, W, H)}
        regions = {**halves, **portraits} if last == "rear_head" else {**halves, "center": portraits["center"], "right": (cx1, 0, W, H)}
    panels = {**halves, **portraits}
    box = (lambda v: _move_box(v, base, panels)) if joins or ar > 1.85 else (lambda v: _sb(v, sx, sy, W, H))
    return {
        "geometry_id": base["geometry_id"],
        "width": W, "height": H, "scale": round(min(sx, sy), 4),
        "resolution_tier": resolution_tier(W, H),
        "body_join_x": bx, "bisector_x": mid, "right_join_x": cx1, "right_split_y": rsy,
        "regions": regions, "portraits": portraits, "body_halves": halves,
        "skin_boxes": {k: box(v) for k, v in base["skin_boxes"].items()},
        "bg_boxes": {k: box(v) for k, v in base["bg_boxes"].items()},
        "wall_fallbacks": {k: box(v) for k, v in base.get("wall_fallbacks", WALL_FALLBACKS).items()},
        "rear_panels": panels,
    }

def to_lab(bgr):
    """Exact 32-bit floating-point CIE Lab (L* in [0,100], a*,b* in [-127,127]) — zero 8-bit quantization or shadow crush."""
    return cv2.cvtColor(bgr.astype(np.float32) * (1.0 / 255.0), cv2.COLOR_BGR2Lab)

def from_lab(lab):
    """Exact 32-bit floating-point CIE Lab -> uint8 BGR with zero 8-bit intermediate rounding."""
    bgr_f = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR)
    return np.clip(np.rint(bgr_f * 255.0), 0, 255).astype(np.uint8)

def lab_median(bgr, box):
    x0, y0, x1, y1 = box
    l = to_lab(bgr[y0:y1, x0:x1])
    return np.array([float(np.median(l[:, :, i])) for i in range(3)], dtype=np.float32)

def studio_wall_mask(bgr):
    """Detects smooth neutral seamless studio backdrop and curved studio floor."""
    lab = to_lab(bgr)
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    return (chroma < 5.5) & (lab[:, :, 0] > 28.0) & (lab[:, :, 0] < 82.0) & (grad < 8.0)

def uniform_wall_color_match(cand_bgr, orig_bgr):
    """
    Float32 per-panel wall-derived Lab offset with shadow-toe & highlight-shoulder rolloff:
    - Zero-op bypass when wall drift < 0.18 dE.
    - Gently tapers L* below L*<18 and above L*>90 so dark garments never crush & whites never clip.
    """
    lo, lc = to_lab(orig_bgr), to_lab(cand_bgr)
    w_o, w_c = studio_wall_mask(orig_bgr), studio_wall_mask(cand_bgr)
    H = orig_bgr.shape[0]
    top_zone = np.zeros_like(w_o)
    top_zone[:int(0.65 * H), :] = True
    both = w_o & w_c & top_zone
    if both.sum() < 400:
        both = w_o & w_c
    if both.sum() < 150:
        return cand_bgr.copy(), [0.0, 0.0, 0.0]
    med_o = np.array([float(np.median(lo[:, :, i][both])) for i in range(3)], dtype=np.float32)
    med_c = np.array([float(np.median(lc[:, :, i][both])) for i in range(3)], dtype=np.float32)
    delta = np.clip(med_o - med_c, [-6.0, -3.5, -3.5], [6.0, 3.5, 3.5])
    if float(np.linalg.norm(delta)) < 0.18:
        return cand_bgr.copy(), [0.0, 0.0, 0.0]
    L = lc[:, :, 0]
    w_toe = np.clip((L - 4.0) / 14.0, 0.0, 1.0) * np.clip((98.0 - L) / 10.0, 0.0, 1.0)
    adj = lc.copy()
    adj[:, :, 0] = np.clip(L + delta[0] * w_toe, 0.0, 100.0)
    adj[:, :, 1] = lc[:, :, 1] + delta[1] * np.clip(w_toe * 1.2, 0.0, 1.0)
    adj[:, :, 2] = lc[:, :, 2] + delta[2] * np.clip(w_toe * 1.2, 0.0, 1.0)
    return from_lab(adj), [round(float(x), 3) for x in delta]

def strip_white_border_line(reg_bgr, bg_luma, edge, max_px=6):
    out = reg_bgr.copy()
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    if edge == "bottom":
        for i in range(1, max_px + 1):
            if float(np.median(gray[-i, :])) > bg_luma + 40 and float((gray[-i, :] > bg_luma + 30).mean()) > 0.55:
                out[-i, :] = out[-(max_px + 2), :]
    elif edge == "top":
        for i in range(max_px):
            if float(np.median(gray[i, :])) > bg_luma + 40 and float((gray[i, :] > bg_luma + 30).mean()) > 0.55:
                out[i, :] = out[max_px + 2, :]
    return out

def bright_line_rows(bgr, cfg):
    """Rows of a leftover light divider on the right-column split: brighter than the picture both above and below it, across most of the width.
    Pale clothing that simply ends at the split is not a divider."""
    y, x0, rs = cfg["right_split_y"], cfg["right_join_x"] + 8, cfg["scale"]
    near, far = max(3, int(round(6 * rs))), max(8, int(round(16 * rs)))
    g = cv2.cvtColor(bgr[max(0, y - far):y + far, x0:cfg["width"] - 8], cv2.COLOR_BGR2GRAY).astype(np.float32)
    c = min(far, y)
    above, below = np.median(g[:max(1, c - near)], 0), np.median(g[c + near:], 0)
    return [int(y - c + i) for i in range(max(0, c - near), min(len(g), c + near)) if float((g[i] > np.maximum(above, below) + 18).mean()) > .55]
