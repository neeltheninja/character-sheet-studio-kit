"""Wave A anchor baseline & Eye/Nose/Lip/Sole/Rear-Head landmark measurement (native 2K & 4K)."""
import json
from pathlib import Path
import cv2
import numpy as np
from .joins import measure_joins
from .landmarks import measure_sheet_landmarks
from .layouts import REAR_LAYOUT, bright_line_rows, scale_layout, studio_wall_mask

def place_probes(im, cfg, wall, landmarks):
    """Move the colour probes onto this sheet's real cheeks, foreheads and open wall, wherever its panels put them."""
    spots = {"center_forehead": ("center", 0, -.60, .34, .18), "center_cheek_L": ("center", -.44, .49, .17, .17), "center_cheek_R": ("center", .44, .49, .17, .17),
             "upper_cheek": ("upper", .52, .62, .24, .20), "lower_cheek": ("lower", -.52, .62, .24, .20)}
    for key in cfg["skin_boxes"]:
        name, dx, dy, w, h = spots[key]
        f, (x0, y0, x1, y1) = landmarks["portraits"].get(name, {}), cfg["portraits"][name]
        if f.get("method", "").startswith(("yunet", "haar")):
            d, cx, cy = f["ipd_px"], (f["eye_L"][0] + f["eye_R"][0]) / 2, f["eye_level_y"]
            box = (max(x0, cx + (dx - w) * d), max(y0, cy + (dy - h) * d), min(x1, cx + (dx + w) * d), min(y1, cy + (dy + h) * d))
            if box[2] - box[0] > 8 and box[3] - box[1] > 8:
                cfg["skin_boxes"][key] = tuple(int(round(v)) for v in box)
    for key, (x0, y0, x1, y1) in cfg["bg_boxes"].items():
        if float(wall[y0:y1, x0:x1].mean()) >= .9:
            continue
        px0, py0, px1, py1 = next(p for p in cfg["rear_panels"].values() if p[0] <= x0 < p[2] and p[1] <= y0 < p[3])
        w, h, zone = x1 - x0, y1 - y0, wall[py0:py0 + (py1 - py0) // 2, px0:px1].astype(np.float32)
        share = cv2.boxFilter(zone, -1, (w, h), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[:zone.shape[0] - h, :zone.shape[1] - w]
        if share.size and share.max() > .5:
            y, x = np.unravel_index(int(np.argmax(share)), share.shape)
            cfg["bg_boxes"][key] = (int(px0 + x), int(py0 + y), int(px0 + x + w), int(py0 + y + h))

def measure_baseline(anchor_path, layout="5view", out_path=None, fit_path=None):
    im = cv2.imread(str(anchor_path))
    if im is None: raise FileNotFoundError(f"Cannot read anchor: {anchor_path}")
    H, W = im.shape[:2]
    fit = json.loads(Path(fit_path).read_text(encoding="utf-8")) if fit_path else None
    if fit and fit["layout"] != layout: raise ValueError(f"the guide is {fit['layout']}, not {layout}")
    edges = measure_joins(im, layout, fit)
    cfg = scale_layout(layout, W, H, edges["joins"])
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)
    mx, mn = rgb.max(2), rgb.min(2)
    sat = (mx - mn) / (mx + 1e-6)
    luma = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    neutral = (sat < 0.085) & (luma > 75) & (luma < 195)
    bg = np.median(rgb[neutral], axis=0)
    bg_hex = "#{:02X}{:02X}{:02X}".format(*(int(round(v)) for v in bg))

    wall_mask = studio_wall_mask(im)
    landmarks = measure_sheet_landmarks(im, layout, cfg)
    place_probes(im, cfg, wall_mask, landmarks)
    def lab_hex(box, is_bg=False, key=None):
        x0, y0, x1, y1 = box
        if is_bg and float(wall_mask[y0:y1, x0:x1].mean()) < 0.50 and key in cfg["wall_fallbacks"]:
            fx0, fy0, fx1, fy1 = cfg["wall_fallbacks"][key]
            if float(wall_mask[fy0:fy1, fx0:fx1].mean()) >= 0.50:
                x0, y0, x1, y1 = fx0, fy0, fx1, fy1
        patch = im[y0:y1, x0:x1]
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        m = np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).reshape(-1, 3), axis=0)
        return {"L": round(float(np.median(lab[:, :, 0] * 100 / 255)), 2), "a": round(float(np.median(lab[:, :, 1] - 128)), 2),
                "b": round(float(np.median(lab[:, :, 2] - 128)), 2), "hex": "#{:02X}{:02X}{:02X}".format(*(int(round(v)) for v in m))}

    sparse = []
    if layout == REAR_LAYOUT:
        meds = []
        for k, (x0, y0, x1, y1) in cfg["regions"].items():
            yy0, yy1 = y0 + int(0.05 * (y1 - y0)), y0 + int(0.78 * (y1 - y0))
            values = rgb[yy0:yy1, x0:x1][neutral[yy0:yy1, x0:x1]]
            if len(values) >= 150: meds.append(np.median(values, axis=0))
            else: sparse.append(k)
        if not meds: raise ValueError("No measurable neutral background")
    else:
        meds = [np.median(rgb[int(0.05 * H):int(0.78 * H), x0:x1][neutral[int(0.05 * H):int(0.78 * H), x0:x1]], axis=0) for (_, (x0, _, x1, _)) in cfg["regions"].items()]
    pdelta = max(float(np.abs(a - b).mean()) for a in meds for b in meds)
    warns = []
    if cfg["right_split_y"] is not None:
        rows = bright_line_rows(im, cfg)
        if rows: warns.append(f"FAIL_DIVIDER_STRIPE_Y={rows}")
    for k in sparse: warns.append("CHECK_WALL_SAMPLE_" + k)

    for k, ok in edges["found"].items():
        if not ok: warns.append("CHECK_PANEL_EDGE_" + k)

    out = {
        "dims": [W, H], "resolution_tier": cfg["resolution_tier"],
        "layout": layout, "geometry_id": cfg["geometry_id"], "warnings": warns,
        "joins": edges["joins"], "join_offsets_px": edges["offsets_px"],
        "panels": {k: list(v) for k, v in cfg["rear_panels"].items()},
        "bg_rgb": [round(float(v), 1) for v in bg], "bg_hex": bg_hex, "panel_delta": round(pdelta, 2),
        "skin": {k: lab_hex(b) for k, b in cfg["skin_boxes"].items()},
        "bg": {k: lab_hex(b, is_bg=True, key=k) for k, b in cfg["bg_boxes"].items()},
        "skin_boxes": {k: list(v) for k, v in cfg["skin_boxes"].items()}, "bg_boxes": {k: list(v) for k, v in cfg["bg_boxes"].items()},
        "landmarks": landmarks,
    }
    if layout == REAR_LAYOUT:
        rx0, ry0, rx1, ry1 = cfg["regions"]["rear_head"]
        out["rear_head"] = {"region": [rx0, ry0, rx1, ry1], "role": "posterior_180",
                            "pixels": (rx1 - rx0) * (ry1 - ry0), "skin_boxes": {}, "orientation_check": "visual_required"}
    if out_path:
        Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
