"""Full-sheet 2K & 4K native pixel-lock composite pipeline (Seedream 5.5 + Nano Banana 3) with Eye/Nose/Lip proofs."""
import json, time
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage
from .align import align_body_figure_silhouette, align_portrait_robust, align_rear_fixed_context, align_rgba_occluder_to_bgr
from .faces import face_points
from .joins import measure_joins
from .landmarks import measure_landmark_proof
from .layouts import REAR_LAYOUT, bright_line_rows, lab_median, scale_layout, strip_white_border_line, studio_wall_mask, to_lab, uniform_wall_color_match
from .mask_engine import build_edit_windows, composite_bodies_vfx, composite_portrait_vfx, guard_panel, read_rear_permissions, rear_surface_vfx
from .retinex import match_local_grain_bgr

def collect_changed_islands(orig_bgr, out_bgr, layout, cfg=None):
    H, W = orig_bgr.shape[:2]
    cfg = cfg or scale_layout(layout, W, H)
    diff_m = (orig_bgr != out_bgr).any(axis=2)
    lo, lt = to_lab(orig_bgr), to_lab(out_bgr)
    dE = np.sqrt(((lo - lt) ** 2).sum(axis=2))
    bx, mid = cfg["body_join_x"], cfg["bisector_x"]
    panel_boxes = [("front", (0, 0, mid, H)), ("rear", (mid, 0, bx, H))] + list(cfg["portraits"].items())
    islands = []
    min_px = max(20, int(round(20 * (cfg["scale"] ** 2))))
    for pname, (x0, y0, x1, y1) in panel_boxes:
        sub_m = diff_m[y0:y1, x0:x1]
        if not sub_m.any():
            continue
        sub_de = dE[y0:y1, x0:x1]
        dk = max(9, int(round(9 * cfg["scale"])) | 1)
        merged = cv2.dilate(sub_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk)))
        n_l, lbl, stats, _ = cv2.connectedComponentsWithStats(merged, 8)
        for k in range(1, n_l):
            m_k = sub_m & (lbl == k)
            px_area = int(m_k.sum())
            if px_area < min_px:
                continue
            ix, iy, iw, ih = int(stats[k, cv2.CC_STAT_LEFT]), int(stats[k, cv2.CC_STAT_TOP]), int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT])
            islands.append({
                "panel": pname,
                "box_px": [x0 + ix, y0 + iy, x0 + ix + iw, y0 + iy + ih],
                "box_norm": [round((x0 + ix) / W, 4), round((y0 + iy) / H, 4), round((x0 + ix + iw) / W, 4), round((y0 + iy + ih) / H, 4)],
                "changed_px": px_area,
                "area_pct": round(100.0 * px_area / (W * H), 3),
                "mean_dE": round(float(sub_de[m_k].mean()), 2),
                "max_dE": round(float(sub_de[m_k].max()), 2),
            })
    islands.sort(key=lambda d: d["changed_px"], reverse=True)
    return islands[:25]

def sheet_geometry(baseline, layout, W, H):
    """Panels and colour probes measured by `csstudio baseline` on this same anchor; without a baseline, the official positions."""
    if not baseline:
        return scale_layout(layout, W, H)  # the command line stops first (require_official) when that would be wrong
    b = json.loads(Path(baseline).read_text(encoding="utf-8"))
    if b.get("layout") != layout or list(b.get("dims", [])) != [W, H]:
        raise ValueError(f"baseline is for {b.get('layout')} {b.get('dims')}, not {layout} [{W}, {H}]")
    cfg = scale_layout(layout, W, H, b["joins"])
    for k in ("skin_boxes", "bg_boxes"):
        cfg[k] = {n: tuple(v) for n, v in b[k].items()}
    return cfg

def require_official(sheet, layout):
    """Without a baseline the official panel positions are used. Stop when this sheet's panels are somewhere else."""
    im = cv2.imread(str(sheet))
    if im is None:
        raise FileNotFoundError(f"cannot read {sheet}")
    m = measure_joins(im, layout)
    off = {k: v for k, v in m["offsets_px"].items() if m["found"][k] and k != "bisector_x" and abs(v) > .02 * im.shape[1]}
    if off:
        raise SystemExit(f"This sheet's panels are not at the official positions {off}: add --baseline baseline.json")

def face_shield(panel_bgr, edited_bgr):
    """Soft mask of the face itself, forehead to chin, from this panel's own landmarks; None without a face.
    Beside the jaw a clear change is the edit itself (an old collar going away), so there only small drift is held back."""
    f = face_points(panel_bgr, strict=True)
    if f is None:
        return None
    x, y, w, h = f["box"]
    top, low = y - .04 * h, max(y + h, f["chin_y"])
    yy, xx = np.mgrid[0:panel_bgr.shape[0], 0:panel_bgr.shape[1]].astype(np.float32)
    r = np.sqrt(((xx - (x + w / 2)) / (.56 * w)) ** 2 + ((yy - (top + low) / 2) / (.53 * (low - top))) ** 2)
    # and the eye, nose and mouth bands the proof looks at, which reach past a turned face
    (lx, ly), (rx, ry), (nx, ny), a, b = f["points"]
    d, ey, my, soft = f["ipd"], (ly + ry) / 2, (a[1] + b[1]) / 2, max(3.0, .10 * f["ipd"])
    m = np.zeros(panel_bgr.shape[:2], np.uint8)
    for x0, y0, x1, y1 in ((min(lx, rx) - .36 * d, ey - .20 * d, max(lx, rx) + .36 * d, ey + .20 * d), (nx - .40 * d, ny - .22 * d, nx + .40 * d, ny + .18 * d), (nx - .48 * d, my - .19 * d, nx + .48 * d, my + .21 * d)):
        cv2.rectangle(m, (int(x0 - soft), int(y0 - soft)), (int(x1 + soft), int(y1 + soft)), 1, -1)
    m = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    bands = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5)[1:-1, 1:-1] / soft, 0, 1)
    big = np.linalg.norm(to_lab(panel_bgr) - to_lab(edited_bgr), axis=2) > 14
    k = max(2, int(.05 * d))
    big = ndimage.binary_dilation(ndimage.binary_opening(big & (r > .74) & (yy > ey), iterations=max(1, k // 4)), iterations=k)
    oval = np.clip((1.06 - r) / .12, 0, 1) * (1 - np.clip(cv2.GaussianBlur(big.astype(np.float32), (0, 0), max(1.0, k / 3)) * 1.6, 0, 1))
    return np.maximum(oval, bands)

def left_beside_window(o_bgr, c_bgr, allowed, rule):
    """Old clothing the new take has replaced but the window does not reach: a clear change that touches the window from outside. Boxes in panel pixels."""
    if not allowed.any():
        return []
    h, w = allowed.shape
    d = np.linalg.norm(cv2.GaussianBlur(to_lab(o_bgr), (0, 0), max(1.0, h / 700)) - cv2.GaussianBlur(to_lab(c_bgr), (0, 0), max(1.0, h / 700)), axis=2) > 16
    keep = np.zeros((h, w), np.uint8)
    for p in (rule.get("protect") or {}).values():
        cv2.fillPoly(keep, [np.int32([[float(v) for v in q.split(",")] for q in p.split()])], 1)
    k = max(3, h // 200)
    out = ndimage.binary_opening(d & ~allowed & ~ndimage.binary_dilation(keep > 0, iterations=k), iterations=max(2, h // 330))
    lab, n = ndimage.label(ndimage.binary_dilation(out, iterations=k))
    edge = ndimage.binary_dilation(allowed, iterations=3 * k)
    boxes = []
    for i, s in enumerate(ndimage.find_objects(lab), 1):
        blob = (lab[s] == i) & out[s]
        if blob.sum() > .0008 * h * w and (blob & edge[s]).any():
            boxes.append([int(s[1].start), int(s[0].start), int(s[1].stop), int(s[0].stop)])
    return boxes

def _load_edit_mask(path, W, H):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None: raise FileNotFoundError(f"Cannot read edit_mask: {path}")
    if m.shape[:2] != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    b = (m > 127)
    pad = max(5, int(round(min(W, H) * 0.01)))
    return cv2.dilate(b.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))) > 0

def run_pixel_lock(anchor, cand, out_path, diag_path, report_path, layout="5view", d1_anchor=None,
                   config_path=None, retinex_detail=False, diff_out=None, edit_mask=None, occluder_matte=None, baseline=None, keep_faces=False):
    t0 = time.time()
    cfg_tune = json.loads(Path(config_path).read_text(encoding="utf-8")) if config_path else {}
    use_retinex = bool(retinex_detail or cfg_tune.get("retinex_detail", False))

    orig, cand_raw = cv2.imread(str(anchor)), cv2.imread(str(cand))
    if orig is None: raise FileNotFoundError(f"Cannot read anchor: {anchor}")
    if cand_raw is None: raise FileNotFoundError(f"Cannot read candidate: {cand}")
    Ha, Wa = orig.shape[:2]; Hc, Wc = cand_raw.shape[:2]

    # Native 2K or 4K layout scaling — NEVER downscales a 4K anchor!
    cfg = sheet_geometry(baseline, layout, Wa, Ha)
    rear_layout = layout == REAR_LAYOUT
    rs = cfg["scale"]

    upscaled_from_lower_res = Wc < Wa * 0.85
    if (Wc, Hc) != (Wa, Ha):
        nh = int(round(Hc * Wa / Wc))
        cand_im = cv2.resize(cand_raw, (Wa, nh), interpolation=cv2.INTER_AREA if Wc > Wa else cv2.INTER_LANCZOS4)
        cand_im = cv2.copyMakeBorder(cand_im, 0, Ha - nh, 0, 0, cv2.BORDER_REPLICATE) if nh < Ha else cand_im[:Ha, :Wa]
    else:
        cand_im = cand_raw.copy()

    # Optional NB3 Level-3 Binary Edit Mask
    em_path = edit_mask or cfg_tune.get("edit_mask")
    edit_mask_full = _load_edit_mask(em_path, Wa, Ha) if em_path else None

    # Optional NB3 SIFT-registered RGBA Foreground Occluder Shield
    occ_path = occluder_matte or cfg_tune.get("occluder_matte")
    occ_full, occ_info = (None, None)
    if occ_path:
        occ_raw, occ_info = align_rgba_occluder_to_bgr(occ_path, orig)
        if occ_info.get("ok"):
            occ_full = occ_raw

    bg_luma = float(np.median([lab_median(orig, b)[0] for b in cfg["bg_boxes"].values()]) * 2.55)
    out = orig.copy()
    alpha_full = np.zeros((Ha, Wa), dtype=np.float32)
    rep = {
        "layout": layout, "geometry_id": cfg["geometry_id"],
        "resolution_tier": cfg["resolution_tier"], "dims": [Wa, Ha], "raw_dims": [Wc, Hc],
        "cross_res_upscaled": upscaled_from_lower_res, "panels": {},
        "geometry_source": "measured_on_anchor" if baseline else "official",
        "panel_rects": {k: list(v) for k, v in cfg["rear_panels"].items()},
    }
    if occ_info is not None:
        rep["occluder_align"] = occ_info
    if em_path:
        rep["edit_mask_applied"] = True

    windows = {}
    if rear_layout:
        permissions, how = read_rear_permissions(report_path, cfg["geometry_id"])
        rep["permissions_source"] = how
        rep["locks"] = {}
        for key, rule in permissions.items():
            x, y, r, b = cfg["rear_panels"][key]
            windows[key] = build_edit_windows((b - y, r - x), rule)

    strip_px = max(6, int(round(6 * rs)))
    for k, (x0, y0, x1, y1) in cfg["portraits"].items():
        o_r, c_r = orig[y0:y1, x0:x1], cand_im[y0:y1, x0:x1]
        occ_r = occ_full[y0:y1, x0:x1] if occ_full is not None else None
        em_r = edit_mask_full[y0:y1, x0:x1] if edit_mask_full is not None else None
        if k == "upper": c_r = strip_white_border_line(c_r, bg_luma, "bottom", strip_px)
        elif k == "lower": c_r = strip_white_border_line(c_r, bg_luma, "top", strip_px)

        if k == "rear_head":
            allowed, detail, _ = windows[k]
            if allowed.any():
                c_r = strip_white_border_line(c_r, bg_luma, "top", strip_px)
                c_al, ainfo = align_rear_fixed_context(c_r, o_r, allowed)
                comp_r, al_r, cinfo = rear_surface_vfx(o_r, c_al, detail)
            else:
                comp_r, al_r = o_r.copy(), np.zeros(o_r.shape[:2], np.float32)
                ainfo, cinfo = {"method": "immutable_parent"}, {"method": "exact_copy"}
        else:
            c_al, ainfo = align_portrait_robust(c_r, o_r)
            comp_r, al_r, cinfo = composite_portrait_vfx(
                o_r, c_al, is_small=(k in ("upper", "lower")), cfg_tune=cfg_tune,
                retinex_detail=use_retinex, align_rms=float(ainfo.get("rms", 0.0)),
                occ_alpha_panel=occ_r, edit_mask_panel=em_r, res_scale=rs,
            )

        if k in windows:
            comp_r, al_r, rep["locks"][k] = guard_panel(o_r, comp_r, al_r, windows[k])
            cinfo["bit_exact_pct"] = round(100.0 * float((comp_r == o_r).all(axis=2).mean()), 4)
            cinfo["edit_area_pct"] = round(100.0 * float((al_r > 0).mean()), 4)
            beside = left_beside_window(o_r, c_al, windows[k][0], permissions[k]) if windows[k][0].any() else []
            if beside:
                rep["locks"][k]["left_behind"] = list(rep["locks"][k].get("left_behind") or []) + beside
                rep["locks"][k]["ok"] = False
        if (keep_faces or cfg_tune.get("keep_faces")) and k != "rear_head":
            m = face_shield(o_r, comp_r)
            if m is not None:
                comp_r = np.where(m[..., None] >= 1, o_r, np.rint(o_r * m[..., None] + comp_r * (1 - m[..., None]))).astype(np.uint8)
                al_r = al_r * (1 - m)
                rep.setdefault("faces_kept", []).append(k)
        out[y0:y1, x0:x1] = comp_r
        alpha_full[y0:y1, x0:x1] = al_r
        rep["panels"][k] = {"align": ainfo, "comp": cinfo}

    bx, mid = cfg["body_join_x"], cfg["bisector_x"]
    o_bod, c_bod = orig[:, 0:bx], cand_im[:, 0:bx]
    occ_bod = occ_full[:, 0:bx] if occ_full is not None else None
    em_bod = edit_mask_full[:, 0:bx] if edit_mask_full is not None else None
    c_bod_col, _ = uniform_wall_color_match(c_bod, o_bod)
    c_bod_al = c_bod_col.copy()
    b_align = {}
    for bk, (sx0, sx1) in [("front", (0, mid)), ("rear", (mid, bx))]:
        c_bod_al[:, sx0:sx1], b_align[bk] = align_body_figure_silhouette(c_bod_col[:, sx0:sx1], o_bod[:, sx0:sx1])
    comp_b, al_b, cinfo_b = composite_bodies_vfx(o_bod, c_bod_al, retinex_detail=use_retinex, occ_alpha_bod=occ_bod, edit_mask_bod=em_bod, res_scale=rs)
    out[:, 0:bx] = comp_b
    alpha_full[:, 0:bx] = al_b
    rep["panels"]["bodies"] = {"align": b_align, "comp": cinfo_b}

    for bk in ("front", "rear"):
        if bk not in windows:
            continue
        x, y, r, b = cfg["rear_panels"][bk]
        sl = np.s_[y:b, x:r]
        out[sl], alpha_full[sl], rep["locks"][bk] = guard_panel(orig[sl], out[sl], alpha_full[sl], windows[bk])
        beside = left_beside_window(orig[sl], c_bod_al[y:b, x:r], windows[bk][0], permissions[bk])
        if beside:
            rep["locks"][bk]["left_behind"] = list(rep["locks"][bk].get("left_behind") or []) + beside
            rep["locks"][bk]["ok"] = False

    if cfg_tune.get("allow_boxes") or cfg_tune.get("protect_quads"):
        allow_g = np.ones((Ha, Wa), dtype=bool)
        if cfg_tune.get("allow_boxes"):
            allow_g[:] = False
            for b in cfg_tune["allow_boxes"]:
                ax0, ay0, ax1, ay1 = [int(round(b[0] * Wa)), int(round(b[1] * Ha)), int(round(b[2] * Wa)), int(round(b[3] * Ha))]
                allow_g[max(0, ay0):min(Ha, ay1), max(0, ax0):min(Wa, ax1)] = True
        for pq in cfg_tune.get("protect_quads", []):
            qm = np.zeros((Ha, Wa), dtype=np.uint8)
            pts = np.array([[int(round(p[0] * Wa)), int(round(p[1] * Ha))] for p in pq], dtype=np.int32)
            cv2.fillConvexPoly(qm, pts, 255)
            allow_g[qm > 0] = False
        out[~allow_g] = orig[~allow_g]
        alpha_full[~allow_g] = 0.0

    # Cross-resolution micro-grain restoration when compositing a 2K take onto a 4K master
    active = alpha_full > 0.002
    if upscaled_from_lower_res and active.any() and not use_retinex:
        ring_g = (cv2.dilate(active.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0) & (~active)
        out = match_local_grain_bgr(out, orig, alpha_full > 0.7, ring_g)

    out[~active] = orig[~active]
    alpha_full[~active] = 0.0

    if rear_layout:
        cinfo_b["bit_exact_pct"] = round(float((out[:, :bx] == o_bod).all(axis=2).mean() * 100.0), 4)
        cinfo_b["edit_area_pct"] = round(float((alpha_full[:, :bx] > 0).mean() * 100.0), 4)
        if Path(out_path).suffix.lower() != ".png":
            raise ValueError("Write lossless PNG for pixel lock")
    cv2.imwrite(str(out_path), out)

    abs_diff = np.abs(out.astype(np.int16) - orig.astype(np.int16))
    outside_max_diff = int(abs_diff[~active].max()) if (~active).any() else 0
    unedited_px = int((~active).sum()); total_px = int(active.size); edited_px = int(active.sum())
    unedited_exact_px = int(((out == orig).all(axis=2) & (~active)).sum())
    occ_solid_max = None
    if occ_full is not None and (occ_full >= 0.96).any():
        occ_solid_max = int(abs_diff[occ_full >= 0.96].max())

    cum_d1_max = None
    if d1_anchor:
        d1 = cv2.imread(str(d1_anchor))
        if d1 is not None and d1.shape == orig.shape:
            d1_unch = (orig == d1).all(axis=2) & (~active)
            cum_d1_max = int(np.abs(out[d1_unch].astype(np.int16) - d1[d1_unch].astype(np.int16)).max()) if d1_unch.any() else 0

    qc_lab, bg_ok = {}, True
    wall_orig_full = studio_wall_mask(orig)
    bg_boxes_eff = {}
    for k, box in list(cfg["skin_boxes"].items()) + list(cfg["bg_boxes"].items()):
        x0, y0, x1, y1 = box
        used_fb = False
        if k in cfg["bg_boxes"]:
            if float(wall_orig_full[y0:y1, x0:x1].mean()) < 0.50 and k in cfg["wall_fallbacks"]:
                fx0, fy0, fx1, fy1 = cfg["wall_fallbacks"][k]
                if float(wall_orig_full[fy0:fy1, fx0:fx1].mean()) >= 0.50:
                    x0, y0, x1, y1 = fx0, fy0, fx1, fy1
                    used_fb = True
            bg_boxes_eff[k] = (x0, y0, x1, y1)
        la, lc = lab_median(orig, (x0, y0, x1, y1)), lab_median(out, (x0, y0, x1, y1))
        dl = lc - la; dE = float(np.linalg.norm(dl))
        be = float(((out[y0:y1, x0:x1] == orig[y0:y1, x0:x1]).all(axis=2)).mean() * 100.0)
        entry = {"dL": round(float(dl[0]), 2), "da": round(float(dl[1]), 2), "db": round(float(dl[2]), 2), "dE": round(dE, 2), "bit_exact_pct": round(be, 1)}
        if used_fb:
            entry["sampled_open_wall_box"] = [x0, y0, x1, y1]
        qc_lab[k] = entry
        if k in cfg["bg_boxes"] and dE > 2.0:
            bg_ok = False

    bg_meds_out = [lab_median(out, b) for b in bg_boxes_eff.values()]
    bg_meds_orig = [lab_median(orig, b) for b in bg_boxes_eff.values()]
    panel_bg_dE = max(float(np.linalg.norm(a - b)) for a in bg_meds_out for b in bg_meds_out)
    panel_bg_dE_orig = max(float(np.linalg.norm(a - b)) for a in bg_meds_orig for b in bg_meds_orig)
    panel_bg_drift = abs(panel_bg_dE - panel_bg_dE_orig)

    landmarks_qc = measure_landmark_proof(orig, out, cand_im, layout, cfg)
    islands = collect_changed_islands(orig, out, layout, cfg)

    rep["zero_change_proof"] = {
        "total_pixels": total_px, "unedited_pixels": unedited_px,
        "unedited_pct": round(100.0 * unedited_px / total_px, 2),
        "unedited_bit_exact_pixels": unedited_exact_px,
        "unedited_bit_exact_pct": round(100.0 * unedited_exact_px / max(1, unedited_px), 4),
        "outside_max_diff": outside_max_diff,
        "cumulative_outside_max_diff": cum_d1_max if cum_d1_max is not None else outside_max_diff,
        "occluder_solid_max_diff": occ_solid_max,
        "edited_pixels": edited_px, "edited_pct": round(100.0 * edited_px / total_px, 2),
        "island_count": len(islands),
    }
    rep["landmarks_qc"] = landmarks_qc
    rep["changed_islands"] = islands
    rep["elapsed_s"] = round(time.time() - t0, 2)
    rep["final_qc"] = {
        "dims": [Wa, Ha], "resolution_tier": cfg["resolution_tier"],
        "whole_bit_exact_pct": round(float(((out == orig).all(axis=2)).mean() * 100.0), 2),
        "panel_bg_dE": round(panel_bg_dE, 2), "panel_bg_drift": round(panel_bg_drift, 2),
        "outside_max_diff": outside_max_diff, "boxes": qc_lab,
    }
    rep["verdict"] = "PASS" if (bg_ok and panel_bg_drift <= 1.5 and outside_max_diff == 0 and occ_solid_max in (None, 0)) else "WARN_REVIEW"

    # a face that moved or changed a little is never intended: a real change to it (glasses, beard) reads as edited_or_occluded
    rep["faces_touched"] = [f"{p}.{b}" for p, v in landmarks_qc["portraits"].items() if v.get("method") == "yunet" for b, q in (v.get("locked") or {}).items() if q["status"] == "shifted_or_touched"]
    if rep["faces_touched"]:
        rep["verdict"] = "WARN_REVIEW"
        rep["hint"] = "the edit reached a face: composite the same raw again with --keep-faces, unless the look changes the face itself"

    if rear_layout:
        if not np.array_equal(cv2.imread(str(out_path)), out):
            raise IOError("PNG verification failed")
        locked = all(s["ok"] for s in rep["locks"].values())
        valid_align = not rep["panels"]["rear_head"]["align"].get("check_alignment", False)
        rows = bright_line_rows(out, cfg)
        rep["final_qc"]["rear_head"] = {"role": "posterior_180", "visual_review_required": True, "bright_join_rows": rows, "locked_metrics_ok": locked, "stable_alignment": valid_align}
        if not locked or not valid_align or rows:
            rep["verdict"] = "WARN_REVIEW"

    if diff_out:
        d_mag = np.clip(abs_diff.mean(axis=2) * 10.0, 0, 255).astype(np.uint8)
        d_col = cv2.applyColorMap(d_mag, cv2.COLORMAP_INFERNO)
        d_col[(abs_diff == 0).all(axis=2)] = 0
        cv2.imwrite(str(diff_out), d_col)

    # Resolution-scaled 6-tile + optional rear diagnostic board
    sy = Ha / 1590.0

    def fit_in(img, w, h):
        """Undistorted, centred on light grey: sheets and panels come in different shapes."""
        s = min(w / img.shape[1], h / img.shape[0])
        r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        box = np.full((h, w, 3), 240, np.uint8)
        y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
        box[y:y + r.shape[0], x:x + r.shape[1]] = r
        return box
    def tile(panel, top, height, size):
        """A centred, undistorted crop of one panel, starting at share `top` of its height."""
        x0, y0, x1, y1 = cfg["portraits"][panel]
        h = min(int(height * sy), y1 - y0); w = min(int(h * size[0] / size[1]), x1 - x0); h = int(w * size[1] / size[0])
        a, b = (x0 + x1 - w) // 2, min(y0 + int(top * (y1 - y0)), y1 - h)
        return cv2.resize(out[b:b + h, a:a + w], size, interpolation=cv2.INTER_AREA)
    p1, p2 = tile("center", .075, 800, (600, 600)), tile("center", .60, 640, (600, 400))
    p4 = fit_in(out[:, :bx], 520, 1000)
    p3 = fit_in(out[:, cfg["portraits"]["upper"][0]:Wa] if "upper" in cfg["portraits"] else out[:, :mid], 420, 1000)
    al_vis = fit_in(cv2.applyColorMap((alpha_full * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS), 600, 338)
    diff_vis = fit_in(cv2.applyColorMap(np.clip(abs_diff.mean(axis=2) * 6.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), 600, 338)
    board = np.full((1020, 2190, 3), 240, dtype=np.uint8)
    board[10:610, 10:610] = p1; board[615:1015, 10:610] = p2
    board[10:1010, 620:1140] = p4; board[10:1010, 1150:1570] = p3
    board[10:348, 1580:2180] = al_vis; board[365:703, 1580:2180] = diff_vis
    if rear_layout:
        rx0, ry0, rx1, ry1 = cfg["portraits"]["rear_head"]
        band = np.full((1020, 1748, 3), 240, np.uint8)
        for j, img in enumerate((orig[ry0:ry1, rx0:rx1], out[ry0:ry1, rx0:rx1], cv2.applyColorMap((alpha_full[ry0:ry1, rx0:rx1] * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS))):
            x = 5 + 581 * j
            band[10:814, x:x + 576] = fit_in(img, 576, 804)
            cv2.putText(band, ("PARENT", "RESULT", "APPLIED ALPHA")[j], (x + 8, 849), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 2)
        rb_h = int(round(128 * sy))
        band[873:1001, 5:541] = cv2.resize(orig[:rb_h, mid:bx], (536, 128), interpolation=cv2.INTER_AREA)
        band[873:1001, 586:1122] = cv2.resize(out[:rb_h, mid:bx], (536, 128), interpolation=cv2.INTER_AREA)
        j0, j1 = max(0, ry0 - int(round(64 * sy))), min(Ha, ry0 + int(round(64 * sy)))
        band[873:1001, 1167:1743] = cv2.resize(out[j0:j1, rx0:rx1], (576, 128), interpolation=cv2.INTER_AREA)
        board = np.vstack((board, np.pad(band, ((0, 0), (0, 442), (0, 0)), constant_values=240)))
        compare = Path(diag_path).with_suffix(".rear.png")
        if not cv2.imwrite(str(compare), band):
            raise IOError("Rear diagnostics write failed")
    cv2.imwrite(str(diag_path), board)

    Path(report_path).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep
