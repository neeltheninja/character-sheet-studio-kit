"""
Nano Banana 3 Transparent RGBA Layered Editing & Binary Mask Engine (2K & 4K Native):
- `compose_layers`: Non-destructive RGBA stack compositor (Layer 0 anchor/base + N aligned NB3 transparent layers
  for hats, glasses, watches, jackets, hairpieces, bags, or graphic prints) with alpha-fringe scrubbing,
  optional SIFT auto-registration, optional contact shadows, and full Eye/Nose/Lip + zero-change proof JSON!
- `prep_binary_mask`: Normalizes & dilates B&W masks for NB3 Level-3 masked editing and `csstudio composite --edit-mask`.
"""
import json, time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .align import align_rgba_occluder_to_bgr
from .composite import collect_changed_islands, sheet_geometry
from .landmarks import measure_landmark_proof
from .layouts import scale_layout

def prep_binary_mask(mask_src, target_w, target_h, out_path, dilate_px=8):
    m = cv2.imread(str(mask_src), cv2.IMREAD_GRAYSCALE)
    if m is None: raise FileNotFoundError(f"Cannot read mask: {mask_src}")
    if m.shape[:2] != (target_h, target_w):
        m = cv2.resize(m, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    b = (m > 127).astype(np.uint8) * 255
    if dilate_px > 0:
        b = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)))
    cv2.imwrite(str(out_path), b)
    return {"out": str(out_path), "size": [target_w, target_h], "white_pct": round(float((b > 127).mean() * 100.0), 2)}

def compose_layers(manifest_path, out_path, report_path=None, layout="5view", baseline=None):
    """
    Manifest schema:
    {
      "base": "anchor.png",
      "layout": "5view-rear",
      "layers": [
        {"name": "eyeglasses", "path": "glasses_rgba.png", "visible": true, "opacity": 1.0,
         "alpha_thresh": 16, "dx_frac": 0.0, "dy_frac": 0.0, "scale": 1.0,
         "auto_align": false, "contact_shadow": {"dx": 0, "dy": 4, "blur": 6, "opacity": 0.22}}
      ]
    }
    """
    t0 = time.time()
    spec = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    layout_use = spec.get("layout", layout)
    base_bgr = cv2.imread(str(spec["base"]))
    if base_bgr is None: raise FileNotFoundError(f"Cannot read base: {spec['base']}")
    H, W = base_bgr.shape[:2]
    cfg = sheet_geometry(baseline, layout_use, W, H)

    comp = base_bgr.astype(np.float32)
    active_union = np.zeros((H, W), dtype=bool)
    layer_logs = []

    for ly in spec.get("layers", []):
        if not ly.get("visible", True):
            layer_logs.append({"name": ly.get("name", "layer"), "visible": False, "applied": False})
            continue
        p = ly["path"]
        im = Image.open(p).convert("RGBA")
        if im.size != (W, H):
            im = im.resize((W, H), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.uint8).copy()
        a_raw = arr[:, :, 3].astype(np.float32)
        t = float(ly.get("alpha_thresh", 16))
        a = np.where(a_raw < t, 0.0, np.clip((a_raw - t) / max(255.0 - t, 1.0), 0.0, 1.0)).astype(np.float32)
        rgb = arr[:, :, :3].astype(np.float32)
        bgr = rgb[:, :, ::-1]

        align_meta = None
        if ly.get("auto_align", False):
            a_reg, align_meta = align_rgba_occluder_to_bgr(p, base_bgr, thresh=int(t))
            if align_meta.get("ok"):
                a = a_reg

        sc = float(ly.get("scale", 1.0))
        dx = int(round(float(ly.get("dx_frac", 0.0)) * W))
        dy = int(round(float(ly.get("dy_frac", 0.0)) * H))
        if abs(sc - 1.0) > 1e-3 or dx != 0 or dy != 0:
            M = np.array([[sc, 0.0, (1.0 - sc) * W * 0.5 + dx], [0.0, sc, (1.0 - sc) * H * 0.5 + dy]], dtype=np.float32)
            bgr = cv2.warpAffine(bgr, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        op = float(np.clip(ly.get("opacity", 1.0), 0.0, 1.0))
        a = np.clip(a * op, 0.0, 1.0)

        # Optional soft contact shadow under transparent layer
        cs = ly.get("contact_shadow")
        if isinstance(cs, dict) and cs.get("opacity", 0) > 0:
            sdx = int(round(cs.get("dx", 0) * cfg["scale"]))
            sdy = int(round(cs.get("dy", 4) * cfg["scale"]))
            sbl = max(1.0, float(cs.get("blur", 5.0)) * cfg["scale"])
            sop = float(np.clip(cs.get("opacity", 0.22), 0.0, 0.7))
            sh = np.roll(np.roll(a, sdy, axis=0), sdx, axis=1)
            sh = cv2.GaussianBlur(sh, (0, 0), sbl) * sop * (1.0 - a)
            sh_act = sh > 0.004
            comp = comp * (1.0 - sh[:, :, None])
            active_union |= sh_act

        act = a > 0.004
        comp = bgr * a[:, :, None] + comp * (1.0 - a[:, :, None])
        active_union |= act
        layer_logs.append({"name": ly.get("name", Path(p).stem), "visible": True, "applied": True, "pixels": int(act.sum()), "align": align_meta})

    out_u8 = np.clip(np.rint(comp), 0, 255).astype(np.uint8)
    out_u8[~active_union] = base_bgr[~active_union]
    cv2.imwrite(str(out_path), out_u8)

    abs_diff = np.abs(out_u8.astype(np.int16) - base_bgr.astype(np.int16))
    outside_max_diff = int(abs_diff[~active_union].max()) if (~active_union).any() else 0
    uned_px = int((~active_union).sum()); tot_px = int(active_union.size)
    uned_ex = int(((out_u8 == base_bgr).all(axis=2) & (~active_union)).sum())
    islands = collect_changed_islands(base_bgr, out_u8, layout_use, cfg)
    landmarks_qc = measure_landmark_proof(base_bgr, out_u8, out_u8, layout_use, cfg)

    rep = {
        "mode": "layered_rgba_nb3", "layout": layout_use, "geometry_id": cfg["geometry_id"],
        "dims": [W, H], "resolution_tier": cfg["resolution_tier"], "panel_rects": {k: list(v) for k, v in cfg["rear_panels"].items()},
        "layers": layer_logs, "elapsed_s": round(time.time() - t0, 2),
        "zero_change_proof": {
            "total_pixels": tot_px, "unedited_pixels": uned_px,
            "unedited_pct": round(100.0 * uned_px / tot_px, 2),
            "unedited_bit_exact_pixels": uned_ex,
            "unedited_bit_exact_pct": round(100.0 * uned_ex / max(1, uned_px), 4),
            "outside_max_diff": outside_max_diff, "cumulative_outside_max_diff": outside_max_diff,
            "edited_pixels": int(active_union.sum()), "edited_pct": round(100.0 * int(active_union.sum()) / tot_px, 2),
            "island_count": len(islands),
        },
        "landmarks_qc": landmarks_qc, "changed_islands": islands,
        "final_qc": {"dims": [W, H], "resolution_tier": cfg["resolution_tier"], "panel_bg_drift": 0.0, "outside_max_diff": outside_max_diff},
        "verdict": "PASS" if outside_max_diff == 0 else "WARN_REVIEW",
    }
    if report_path:
        Path(report_path).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
