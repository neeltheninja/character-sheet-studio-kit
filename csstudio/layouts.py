"""Resolution-agnostic 16:9 studio character-sheet layout geometry (native 2K & 4K) + float32 CIE Lab utilities."""
import cv2
import numpy as np

# Canonical 2K reference canvas (16:9). Exact pixel match at 2828x1590; scales proportionally to ANY 2K or 4K 16:9 size!
W0, H0 = 2828, 1590
REAR_LAYOUT = "5view-rear"

LAYOUTS = {
    "5view": {
        "geometry_id": "f8-neck-v1",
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

def scale_layout(layout, W, H):
    """Returns exact panel/probe geometry scaled to ANY 16:9 2K or 4K resolution (identity at 2828x1590)."""
    ar = W / max(1.0, float(H))
    if not (1.60 <= ar <= 1.95):
        raise ValueError(f"Character sheet must be 16:9 landscape, got {W}x{H} (ar={ar:.3f})")
    base = LAYOUTS[layout]
    if (W, H) == (W0, H0):
        out = dict(base)
        out["width"] = W; out["height"] = H; out["scale"] = 1.0
        out["resolution_tier"] = "2K"
        out["wall_fallbacks"] = dict(WALL_FALLBACKS)
        out["rear_panels"] = dict(REAR_PANELS)
        return out
    sx, sy = W / float(W0), H / float(H0)
    bx = int(round(base["body_join_x"] * sx))
    mid = int(round(base["bisector_x"] * sx))
    rsy = int(round(base["right_split_y"] * sy)) if base["right_split_y"] is not None else None
    cx1 = int(round(2252 * sx)) if layout != "3view" else W

    if layout == "3view":
        regions = {"front": (0, 0, mid, H), "rear": (mid, 0, bx, H), "center": (bx, 0, W, H)}
        portraits = {"center": (bx, 0, W, H)}
    elif layout == "5view":
        regions = {"front": (0, 0, mid, H), "rear": (mid, 0, bx, H), "center": (bx, 0, cx1, H), "right": (cx1, 0, W, H)}
        portraits = {"center": (bx, 0, cx1, H), "upper": (cx1, 0, W, rsy), "lower": (cx1, rsy, W, H)}
    else:
        regions = {"front": (0, 0, mid, H), "rear": (mid, 0, bx, H), "center": (bx, 0, cx1, H), "upper": (cx1, 0, W, rsy), "rear_head": (cx1, rsy, W, H)}
        portraits = {"center": (bx, 0, cx1, H), "upper": (cx1, 0, W, rsy), "rear_head": (cx1, rsy, W, H)}

    body_halves = {"front": (0, 0, mid, H), "rear": (mid, 0, bx, H)}
    rear_panels = {"front": (0, 0, mid, H), "rear": (mid, 0, bx, H), "center": (bx, 0, cx1, H), "upper": (cx1, 0, W, rsy or H // 2), "rear_head": (cx1, rsy or H // 2, W, H)}
    return {
        "geometry_id": base["geometry_id"],
        "width": W, "height": H, "scale": round(min(sx, sy), 4),
        "resolution_tier": resolution_tier(W, H),
        "body_join_x": bx, "bisector_x": mid, "right_split_y": rsy,
        "regions": regions, "portraits": portraits, "body_halves": body_halves,
        "skin_boxes": {k: _sb(v, sx, sy, W, H) for k, v in base["skin_boxes"].items()},
        "bg_boxes": {k: _sb(v, sx, sy, W, H) for k, v in base["bg_boxes"].items()},
        "wall_fallbacks": {k: _sb(v, sx, sy, W, H) for k, v in WALL_FALLBACKS.items()},
        "rear_panels": rear_panels,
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
