"""Wave A anchor baseline & Eye/Nose/Lip/Sole/Rear-Head landmark measurement (native 2K & 4K)."""
import json
from pathlib import Path
import cv2
import numpy as np
from .landmarks import measure_sheet_landmarks
from .layouts import scale_layout, studio_wall_mask

def measure_baseline(anchor_path, layout="5view", out_path=None):
    im = cv2.imread(str(anchor_path))
    if im is None: raise FileNotFoundError(f"Cannot read anchor: {anchor_path}")
    H, W = im.shape[:2]
    cfg = scale_layout(layout, W, H)
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)
    mx, mn = rgb.max(2), rgb.min(2)
    sat = (mx - mn) / (mx + 1e-6)
    luma = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    neutral = (sat < 0.085) & (luma > 75) & (luma < 195)
    bg = np.median(rgb[neutral], axis=0)
    bg_hex = "#{:02X}{:02X}{:02X}".format(*(int(round(v)) for v in bg))

    wall_mask = studio_wall_mask(im)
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
    if layout == "5view-rear":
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
    if layout in ("5view", "5view-rear"):
        rs = cfg["scale"]; rsy = cfg["right_split_y"]; rx0 = cfg["portraits"]["upper"][0]
        s0, s1 = max(0, rsy - int(round(4 * rs))), min(H, rsy + int(round(6 * rs)))
        strip = cv2.cvtColor(im[s0:s1, rx0 + 8:W - 8], cv2.COLOR_BGR2GRAY)
        bg_l = float(bg @ np.array([0.299, 0.587, 0.114]))
        bright_rows = [s0 + i for i in range(strip.shape[0]) if float(np.median(strip[i])) > bg_l + 45]
        if bright_rows: warns.append(f"FAIL_DIVIDER_STRIPE_Y={bright_rows}")
    for k in sparse: warns.append("CHECK_WALL_SAMPLE_" + k)

    out = {
        "dims": [W, H], "resolution_tier": cfg["resolution_tier"],
        "layout": layout, "geometry_id": cfg["geometry_id"], "warnings": warns,
        "bg_rgb": [round(float(v), 1) for v in bg], "bg_hex": bg_hex, "panel_delta": round(pdelta, 2),
        "skin": {k: lab_hex(b) for k, b in cfg["skin_boxes"].items()},
        "bg": {k: lab_hex(b, is_bg=True, key=k) for k, b in cfg["bg_boxes"].items()},
        "landmarks": measure_sheet_landmarks(im, layout),
    }
    if layout == "5view-rear":
        rx0, ry0, rx1, ry1 = cfg["regions"]["rear_head"]
        out["rear_head"] = {"region": [rx0, ry0, rx1, ry1], "role": "posterior_180",
                            "pixels": (rx1 - rx0) * (ry1 - ry0), "skin_boxes": {}, "orientation_check": "visual_required"}
    if out_path:
        Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
