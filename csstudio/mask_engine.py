"""
VFX-Grade 7-Technique Character Sheet Masking Engine (pure OpenCV / NumPy / SciPy):
  1. Wall-Adjacent Hair Soft Alpha Matting (Trimap + studio-wall color-line alpha for 1px flyaways, zero halo)
  2. Multi-Scale Joint-Luminance Guided Filter (razor-sharp edge snapping on skin/collars/eyeglasses)
  3. Dark-on-Dark & Tone-on-Tone Solid Garment Closure + Unchanged Skin/Hand Protection on bodies
  4. Dual-Path Thin-Feature Preserver (wire-frame glasses, gold chains, studs, watches, hairpins never eroded)
  5. Automatic Unchanged-Foreground Occluder Shield (hair/beard over collar) + optional SIFT RGBA occluder_matte
  6. Shadow-Aware Luminance-Only Contact Shadow Tail Extension (collars, scarves, hats, hems, soles)
  7. Hard Bit-Exact Snapback Enforcement (outside_max_diff == 0) + Guarded 5view-rear Posterior Window
"""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage
from .align import hybrid_diff
from .layouts import REAR_PANELS, studio_wall_mask, to_lab, uniform_wall_color_match
from .retinex import chromatic_retinex_detail_bgr

def _joint_guided_alpha(orig_bgr, cand_bgr, init_alpha, radius_fine=4, radius_med=8):
    """Multi-scale Joint-Luminance Guided Filter snapping cleanly to BOTH orig & cand physical edges."""
    g_o = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g_c = cv2.cvtColor(cand_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    joint_rgb = 0.5 * (orig_bgr.astype(np.float32) / 255.0) + 0.5 * (cand_bgr.astype(np.float32) / 255.0)
    gf_fine = np.clip(cv2.ximgproc.guidedFilter(joint_rgb, init_alpha, radius=radius_fine, eps=5e-4), 0.0, 1.0)
    gf_med = np.clip(cv2.ximgproc.guidedFilter(cand_bgr.astype(np.float32) / 255.0, init_alpha, radius=radius_med, eps=1.5e-3), 0.0, 1.0)
    # Use fine joint snapping near strong physical edges, smooth medium guide across soft transitions
    edge_mag = np.maximum(
        np.hypot(cv2.Sobel(g_o, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_o, cv2.CV_32F, 0, 1, ksize=3)),
        np.hypot(cv2.Sobel(g_c, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_c, cv2.CV_32F, 0, 1, ksize=3)),
    )
    w_edge = np.clip(edge_mag * 6.0, 0.0, 1.0)
    return np.clip(w_edge * gf_fine + (1.0 - w_edge) * gf_med, 0.0, 1.0)

def _wall_hair_soft_alpha(orig_bgr, cand_bgr, changed_mask, is_small=False):
    """
    Technique 1: Wall-Adjacent Hair & Wispy Flyaway Soft Matting.
    Inside the unknown fringe between a changed hair/garment silhouette and agreed neutral studio wall,
    measures sub-pixel color departure from local studio wall RGB so 1px wispy flyaways keep silky alpha!
    """
    wall_o = studio_wall_mask(orig_bgr)
    wall_c = studio_wall_mask(cand_bgr)
    wall_any = wall_o | wall_c
    r_fringe = 9 if is_small else 14
    fringe = (cv2.dilate(changed_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_fringe + 1, 2 * r_fringe + 1))) > 0) & (~changed_mask) & wall_any
    if not fringe.any():
        return np.zeros(orig_bgr.shape[:2], dtype=np.float32), fringe

    wall_both = wall_o & wall_c
    if wall_both.sum() < 100:
        return np.zeros(orig_bgr.shape[:2], dtype=np.float32), fringe
    wall_rgb = np.median(orig_bgr[wall_both].astype(np.float32), axis=0).reshape(1, 1, 3)
    # Distance of cand (new wisps) and orig (removed wisps) from pure studio wall color
    d_c = np.linalg.norm(cand_bgr.astype(np.float32) - wall_rgb, axis=2)
    d_o = np.linalg.norm(orig_bgr.astype(np.float32) - wall_rgb, axis=2)
    d_pair = np.linalg.norm(cand_bgr.astype(np.float32) - orig_bgr.astype(np.float32), axis=2)
    # Smoothly rescue any true strand/wisp departure (>7 RGB from wall & >6 RGB change) while fading to 0 in clean air
    wisp_strength = np.clip((np.maximum(d_c, d_o) - 6.5) / 22.0, 0.0, 1.0) * np.clip((d_pair - 5.5) / 14.0, 0.0, 1.0)
    dist = cv2.distanceTransform((~changed_mask).astype(np.uint8), cv2.DIST_L2, 5)
    radial_falloff = np.clip(1.0 - dist / float(r_fringe + 1), 0.0, 1.0)
    hair_alpha = np.where(fringe, np.maximum(wisp_strength * np.clip(radial_falloff * 1.4, 0.0, 1.0), radial_falloff * 0.85 * wall_both.astype(np.float32)), 0.0)
    return cv2.GaussianBlur(hair_alpha.astype(np.float32), (0, 0), 1.4), fringe

def _thin_feature_rescue(orig_bgr, cand_bgr, D, color_d, edge_band_wall, is_small=False, align_rms=0.0):
    """
    Technique 4: Dual-Path Thin-Feature Preserver.
    Rescues coherent thin accessories (wire-frame glasses, chains, studs, watches, narrow pins) that
    standard anti-sliver erosion could remove, strictly filtering out 1px alignment shimmer.
    """
    if align_rms > 0.9:
        return np.zeros(D.shape, dtype=bool)
    # High chromatic/perceptual contrast thin features (glasses rims, metallic chains, earrings, watch bezels)
    strong_thin = (color_d > 15.0) & (~edge_band_wall)
    if not strong_thin.any():
        return np.zeros(D.shape, dtype=bool)
    # Suppress 1px shimmer right along strong unchanged edges in orig
    go = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    orig_edge = np.hypot(cv2.Sobel(go, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(go, cv2.CV_32F, 0, 1, ksize=3)) > 65.0
    orig_edge_1px = cv2.dilate(orig_edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # A genuine thin accessory extends beyond 1px orig edge jitter OR has huge color shift (>22 dE)
    cand_thin = strong_thin & ((~orig_edge_1px) | (color_d > 22.0))
    lbl, n = ndimage.label(cand_thin, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(D.shape, dtype=bool)
    min_px = 14 if is_small else 24
    rescue = np.zeros(D.shape, dtype=bool)
    counts = np.bincount(lbl.ravel())
    slices = ndimage.find_objects(lbl)
    for k in range(1, n + 1):
        if counts[k] < min_px:
            continue
        sl = slices[k - 1]
        if sl is None:
            continue
        bh = sl[0].stop - sl[0].start
        bw = sl[1].stop - sl[1].start
        # Require either compact stud/pin (area >= min_px, mean color_d > 18) OR coherent thin stroke (span >= 12px)
        sub = (lbl[sl] == k)
        mean_cd = float(color_d[sl][sub].mean())
        if (max(bh, bw) >= 10 and mean_cd >= 16.5) or (counts[k] >= min_px * 2 and mean_cd >= 17.0):
            rescue[sl] |= sub
    return rescue

def _shadow_tail_extension(orig_bgr, cand_bgr, changed_mask, is_small=False):
    """
    Technique 6: Contact Shadow & Ambient Occlusion Luminance Tail Extension.
    Captures soft cast shadows (under collars, scarves, glasses nose-pads, hat brims, hems, soles)
    within 10-16 px of changed items WITHOUT tinting bright unshaded skin or studio wall.
    """
    rad = 10 if is_small else 16
    ring = (cv2.dilate(changed_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) > 0) & (~changed_mask)
    if not ring.any():
        return np.zeros(orig_bgr.shape[:2], dtype=np.float32)
    lo, lc = to_lab(orig_bgr), to_lab(cand_bgr)
    dL = lc[:, :, 0] - lo[:, :, 0]  # negative where cand casts a darker contact shadow
    dC = np.hypot(lc[:, :, 1] - lo[:, :, 1], lc[:, :, 2] - lo[:, :, 2])
    # Pure darkening shadow: L drops >= 2.2 while chroma stays steady (< 3.8)
    shadow_score = np.clip((-dL - 2.0) / 7.5, 0.0, 1.0) * np.clip((4.2 - dC) / 2.2, 0.0, 1.0)
    dist = cv2.distanceTransform((~changed_mask).astype(np.uint8), cv2.DIST_L2, 5)
    falloff = np.clip(1.0 - dist / float(rad + 1), 0.0, 1.0)
    tail = np.where(ring, shadow_score * falloff, 0.0).astype(np.float32)
    return cv2.GaussianBlur(tail, (0, 0), 2.2)

def _unchanged_foreground_shield(orig_bgr, cand_bgr, changed_mask):
    """
    Technique 5a: Automatic Unchanged-Foreground Protection.
    Protects stationary dark hair/beard or skin edges that cross over an edited collar/garment when
    orig and cand agree closely in color & gradient direction inside the fringe.
    """
    border = changed_mask & (~(cv2.erode(changed_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0))
    if not border.any():
        return np.zeros(orig_bgr.shape[:2], dtype=np.float32)
    lo, lc = to_lab(orig_bgr), to_lab(cand_bgr)
    dE = np.sqrt(((lo - lc) ** 2).sum(axis=2))
    go = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gc = cv2.cvtColor(cand_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ogx, ogy = cv2.Sobel(go, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(go, cv2.CV_32F, 0, 1, ksize=3)
    cgx, cgy = cv2.Sobel(gc, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gc, cv2.CV_32F, 0, 1, ksize=3)
    on = np.hypot(ogx, ogy) + 1e-4; cn = np.hypot(cgx, cgy) + 1e-4
    cos_sim = (ogx * cgx + ogy * cgy) / (on * cn)
    agree = border & (~studio_wall_mask(orig_bgr)) & (dE < 5.5) & (cos_sim > 0.80) & (on > 12.0)
    if agree.sum() < 40:
        return np.zeros(orig_bgr.shape[:2], dtype=np.float32)
    return cv2.GaussianBlur(agree.astype(np.float32), (0, 0), 1.5)

def composite_portrait_vfx(orig_bgr, aligned_cand_bgr, is_small=False, cfg_tune=None, retinex_detail=False, align_rms=0.0, occ_alpha_panel=None, edit_mask_panel=None, res_scale=1.0):
    """VFX-grade 2K & 4K resolution-scaled portrait compositor with 7 masking techniques + optional NB3 edit_mask & occluder."""
    cfg_tune = cfg_tune or {}
    rs = max(0.75, min(2.5, float(res_scale)))
    thr_hi = float(cfg_tune.get("change_thr", 11.0))
    thr_lo = float(cfg_tune.get("low_thr", 4.8))
    cand_col, d_wall = uniform_wall_color_match(aligned_cand_bgr, orig_bgr)
    if retinex_detail:
        cand_col = chromatic_retinex_detail_bgr(orig_bgr, cand_col)

    D, color_d = hybrid_diff(orig_bgr, cand_col, sigma=1.1 * rs, global_skin_comp=True)
    _, color_d_smooth = hybrid_diff(orig_bgr, cand_col, sigma=1.6 * rs, global_skin_comp=True)

    wall_o_edge = studio_wall_mask(orig_bgr)
    eb = max(8, int(round(10 * rs)))
    edge_band = np.zeros(D.shape, dtype=bool)
    edge_band[:, :eb] = True; edge_band[:, -eb:] = True; edge_band[:max(6, int(round(8 * rs))), :] = True
    edge_band_wall = edge_band & wall_o_edge

    # Path A: Macro garment / hair / collar / dark-on-dark core
    ke_sz = max(3, int(round((3 if is_small else 5) * rs)) | 1)
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ke_sz, ke_sz))
    thick_struct = cv2.erode((D > max(8.0, thr_hi - 0.5)).astype(np.uint8), k_er) > 0
    m_high = ((color_d_smooth > thr_hi) | thick_struct) & (~edge_band_wall)

    # Path B: Dual-path thin-feature preserver (wire glasses, chains, studs, pins)
    thin_rescue = _thin_feature_rescue(orig_bgr, cand_col, D, color_d, edge_band_wall, is_small=is_small, align_rms=align_rms)

    # Optional NB3 Level-3 Binary Edit Mask hard spatial gate
    if edit_mask_panel is not None:
        m_high &= edit_mask_panel
        thin_rescue &= edit_mask_panel

    m_low = ((D > thr_lo) | thin_rescue) & (~edge_band_wall)
    if edit_mask_panel is not None:
        m_low &= edit_mask_panel

    min_area = int(round((45 if is_small else 85) * (rs ** 2)))
    lbl, n = ndimage.label(m_high)
    if n > 0:
        counts = np.bincount(lbl.ravel())
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = counts[1:] >= min_area
        m_high_clean = keep[lbl] | thin_rescue
    else:
        m_high_clean = m_high | thin_rescue

    lbl_l, nl = ndimage.label(m_low)
    if nl > 0 and m_high_clean.any():
        touched = np.unique(lbl_l[m_high_clean])
        touched = touched[touched > 0]
        changed = np.isin(lbl_l, touched) | thin_rescue
    else:
        changed = m_high_clean.copy()

    # Silhouette-jitter pruner: drop faint alignment slivers along unchanged face/wall contours
    lbl_c, nc = ndimage.label(changed)
    if nc > 0:
        pruned = np.zeros_like(changed)
        lo_p, lc_p = to_lab(orig_bgr), to_lab(cand_col)
        true_de = np.sqrt(((lo_p - lc_p) ** 2).sum(axis=2))
        min_sliv = int(round((350 if is_small else 700) * (rs ** 2)))
        for cid in range(1, nc + 1):
            cm = (lbl_c == cid)
            if (cm & thin_rescue).any():
                pruned |= cm
                continue
            mean_de_c = float(true_de[cm].mean())
            p90_de_c = float(np.percentile(true_de[cm], 90))
            if mean_de_c >= 9.0 or (mean_de_c >= 6.5 and p90_de_c >= 18.0 and cm.sum() >= min_sliv):
                pruned |= cm
        changed = pruned

    changed = ndimage.binary_fill_holes(changed)
    cl_sz = max(5, int(round(7 * rs)) | 1)
    changed_u8 = cv2.morphologyEx(changed.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cl_sz, cl_sz)))
    changed = ndimage.binary_fill_holes(changed_u8 > 127) | thin_rescue

    wall_both = studio_wall_mask(orig_bgr) & studio_wall_mask(cand_col)
    wall_dil = max(6, int(round((8 if is_small else 12) * rs)))
    skin_dil = max(2, int(round((3 if is_small else 4) * rs)))
    dil_wall = cv2.dilate(changed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wall_dil + 1, 2 * wall_dil + 1))) > 0
    dil_skin = cv2.dilate(changed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * skin_dil + 1, 2 * skin_dil + 1))) > 0
    mask_exp = ndimage.binary_fill_holes(changed | dil_skin | (dil_wall & wall_both))

    m_f = mask_exp.astype(np.float32)
    alpha_gf = _joint_guided_alpha(orig_bgr, cand_col, m_f, radius_fine=max(3, int(round((3 if is_small else 4) * rs))), radius_med=max(6, int(round((6 if is_small else 8) * rs))))
    alpha_blur = cv2.GaussianBlur(m_f, (0, 0), (3.0 if is_small else 4.0) * rs)
    wall_soft = cv2.GaussianBlur(wall_both.astype(np.float32), (0, 0), 2.5 * rs)
    alpha = wall_soft * alpha_blur + (1.0 - wall_soft) * alpha_gf

    hair_wisp_al, _ = _wall_hair_soft_alpha(orig_bgr, cand_col, changed, is_small=is_small)
    alpha = np.maximum(alpha, hair_wisp_al)

    shadow_tail = _shadow_tail_extension(orig_bgr, cand_col, changed, is_small=is_small)
    alpha = np.maximum(alpha, shadow_tail)

    core_solid = (cv2.erode(changed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) | thin_rescue
    alpha[core_solid] = 1.0

    fg_shield = _unchanged_foreground_shield(orig_bgr, cand_col, changed)
    alpha = np.where(thin_rescue, alpha, alpha * (1.0 - 0.85 * fg_shield))

    if occ_alpha_panel is not None:
        alpha = np.clip(alpha * (1.0 - occ_alpha_panel), 0.0, 1.0)
    if edit_mask_panel is not None:
        alpha[~edit_mask_panel] = 0.0

    far_k = max(15, int(round(19 * rs)) | 1)
    far_unch = ~(cv2.dilate((mask_exp | (hair_wisp_al > 0.03) | (shadow_tail > 0.03)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (far_k, far_k))) > 0)
    alpha[far_unch] = 0.0
    alpha = np.clip(alpha, 0.0, 1.0)
    act = alpha > 0.002

    comp = cand_col.astype(np.float32) * alpha[:, :, None] + orig_bgr.astype(np.float32) * (1.0 - alpha[:, :, None])
    comp_u8 = np.clip(np.round(comp), 0, 255).astype(np.uint8)
    comp_u8[~act] = orig_bgr[~act]
    alpha[~act] = 0.0

    return comp_u8, alpha, {
        "d_wall": d_wall,
        "thin_rescue_px": int(thin_rescue.sum()),
        "shadow_tail_px": int((shadow_tail > 0.08).sum()),
        "edit_area_pct": round(float(act.mean() * 100.0), 2),
        "bit_exact_pct": round(float(((comp_u8 == orig_bgr).all(axis=2)).mean() * 100.0), 2),
        "wall_bit_exact_pct": round(float(((comp_u8 == orig_bgr).all(axis=2)[wall_both]).mean() * 100.0), 2) if wall_both.any() else 0.0,
    }

def composite_bodies_vfx(orig_bod, cand_bod_aligned, retinex_detail=False, occ_alpha_bod=None, edit_mask_bod=None, res_scale=1.0):
    """Unified 2K & 4K left body canvas compositor with dark-on-dark solid closure + optional NB3 edit_mask/occluder."""
    rs = max(0.75, min(2.5, float(res_scale)))
    cand_col, d_wall = uniform_wall_color_match(cand_bod_aligned, orig_bod)
    if retinex_detail:
        cand_col = chromatic_retinex_detail_bgr(orig_bod, cand_col)
    D, color_d = hybrid_diff(orig_bod, cand_col, sigma=1.1 * rs, global_skin_comp=False)

    wall_both = studio_wall_mask(orig_bod) & studio_wall_mask(cand_col)
    fg_union = (~wall_both) | (D > 7.2)
    fg_union[:, :4] = False; fg_union[:, -4:] = False

    op_k = max(5, int(round(5 * rs)) | 1); cl_k = max(17, int(round(21 * rs)) | 1)
    fg_u8 = cv2.morphologyEx(fg_union.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (op_k, op_k)))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cl_k, cl_k)))
    fg_solid = ndimage.binary_fill_holes(fg_u8 > 127)

    lbl, n = ndimage.label(fg_solid)
    changed = np.zeros_like(fg_solid)
    min_comp = int(round(300 * (rs ** 2)))
    for idx in range(1, n + 1):
        comp_m = (lbl == idx)
        if comp_m.sum() < min_comp:
            continue
        frac_edited = float((D[comp_m] > 7.8).mean())
        frac_subtle = float((D[comp_m] > 4.6).mean())
        if frac_edited > 0.06 or frac_subtle > 0.22:
            changed |= comp_m
        elif (D[comp_m] > 9.0).sum() >= int(35 * rs) or (color_d[comp_m] > 14.0).sum() >= int(20 * rs):
            m_hi = comp_m & ((D > 9.0) | (color_d > 14.0))
            m_lo = comp_m & (D > 4.2)
            l2, n2 = ndimage.label(m_lo)
            if n2 > 0 and m_hi.any():
                t2 = np.unique(l2[m_hi]); t2 = t2[t2 > 0]
                changed |= ndimage.binary_fill_holes(np.isin(l2, t2))

    if edit_mask_bod is not None:
        changed &= edit_mask_bod

    shadow_tail = _shadow_tail_extension(orig_bod, cand_col, changed, is_small=False)
    dil_k = max(15, int(round(19 * rs)) | 1)
    mask_exp = cv2.dilate(changed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))) > 0
    alpha = cv2.GaussianBlur(mask_exp.astype(np.float32), (0, 0), 4.2 * rs)
    alpha = np.maximum(alpha, shadow_tail)
    alpha[changed] = 1.0
    if occ_alpha_bod is not None:
        alpha = np.clip(alpha * (1.0 - occ_alpha_bod), 0.0, 1.0)
    if edit_mask_bod is not None:
        alpha[~edit_mask_bod] = 0.0
    far_unch = ~(cv2.dilate((mask_exp | (shadow_tail > 0.03)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))) > 0)
    alpha[far_unch] = 0.0
    alpha = np.clip(alpha, 0.0, 1.0)
    act = alpha > 0.002

    comp = cand_col.astype(np.float32) * alpha[:, :, None] + orig_bod.astype(np.float32) * (1.0 - alpha[:, :, None])
    comp_u8 = np.clip(np.round(comp), 0, 255).astype(np.uint8)
    comp_u8[~act] = orig_bod[~act]
    alpha[~act] = 0.0
    return comp_u8, alpha, {
        "d_wall": d_wall,
        "edit_area_pct": round(float(act.mean() * 100.0), 2),
        "bit_exact_pct": round(float(((comp_u8 == orig_bod).all(axis=2)).mean() * 100.0), 2),
        "wall_bit_exact_pct": round(float(((comp_u8 == orig_bod).all(axis=2)[wall_both]).mean() * 100.0), 2) if wall_both.any() else 0.0,
    }

# --- 5view-rear Strict Posterior Permission Guard ---
def read_rear_permissions(report, geometry_id="f8-neck-rear-v1"):
    sidecar = Path(report).with_suffix(".rear.json")
    if not sidecar.exists():
        return {"rear_head": {}}, "default_freeze"
    doc = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {"geometry_id", "panels"} or doc["geometry_id"] != geometry_id:
        raise ValueError(f"Expected {geometry_id} and panels only")
    panels = doc["panels"]
    if not isinstance(panels, dict) or "rear_head" not in panels or set(panels) - set(REAR_PANELS):
        raise ValueError("Missing rear_head or unknown panel; do not substitute lower or rear")
    return panels, "per_take"

def build_edit_windows(shape, rule):
    if not isinstance(rule, dict) or set(rule) - {"allow", "protect", "detail"}:
        raise ValueError("Window keys: allow, protect and detail")
    h, w = shape[:2]
    def raster(key):
        z = np.zeros((h, w), np.uint8)
        polys = rule.get(key, {})
        if not isinstance(polys, dict):
            raise ValueError("Expected named polygons")
        for points in polys.values():
            if not isinstance(points, str):
                raise ValueError("Use x,y x,y ...")
            v = np.array([tuple(map(int, s.split(","))) for s in points.split()], np.float64)
            if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3 or (v < 0).any() or (v[:, 0] >= w).any() or (v[:, 1] >= h).any():
                raise ValueError(f"Invalid local polygon coordinates: use x=0..{w - 1}, y=0..{h - 1} for this panel")
            v = v.astype(np.int32)
            if cv2.contourArea(v) < 1:
                raise ValueError("Empty polygon")
            cv2.fillPoly(z, [v], 1)
        return z.astype(bool)
    allow = raster("allow") & ~raster("protect")
    detail = raster("detail")
    if rule and not allow.any():
        raise ValueError("No editable area. Use {} for full freeze.")
    if allow.all() or (detail & ~allow).any():
        raise ValueError("Keep protected pixels; detail must fit within allow")
    if not allow.any():
        return allow, detail, np.zeros((h, w), np.float32)
    dist = cv2.distanceTransform(allow.astype(np.uint8), cv2.DIST_L2, 5)
    f = np.clip(dist / 6.0, 0, 1)
    f = f * f * (3.0 - 2.0 * f)
    if (detail & (f < 1)).any():
        raise ValueError("Leave six pixels inside the window around detail")
    return allow, detail, f

def rear_surface_vfx(o, c, detail):
    """Non-facial posterior surface compositor with studio-wall hair matting, collar-edge stop, and detail-seed preservation."""
    cc, delta = uniform_wall_color_match(c, o)
    if not any(delta):
        cc = c.copy()
    d, color = hybrid_diff(o, cc, sigma=0.8, global_skin_comp=False)
    seed = ((d > 10.5) | (color > 9.0))
    labels, _ = ndimage.label(seed, structure=np.ones((3, 3)))
    seed = (labels != 0) & (np.bincount(labels.ravel())[labels] >= 14)
    seed |= detail
    # Stop propagation cleanly at true collar/garment edge (prevents creeping onto unchanged bare nape skin)
    area = ndimage.binary_propagation(seed, mask=((d > 6.2) & (color > 5.0)) | seed, structure=np.ones((3, 3)))
    area = cv2.morphologyEx(area.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    both = studio_wall_mask(o) & studio_wall_mask(cc)
    def expand(r): return cv2.dilate(area, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    support = np.where(both, expand(8), expand(2)).astype(np.float32)
    gf = _joint_guided_alpha(o, cc, support, radius_fine=3, radius_med=6)
    wall = cv2.GaussianBlur(both.astype(np.float32), (0, 0), 2.5)
    alpha = np.clip((1.0 - wall) * gf + wall * cv2.GaussianBlur(support, (0, 0), 3.0), 0.0, 1.0)
    wisp_al, _ = _wall_hair_soft_alpha(o, cc, area > 0, is_small=True)
    alpha = np.maximum(alpha, wisp_al)
    alpha[expand(16) == 0] = 0.0
    alpha[(area > 0) | detail] = 1.0
    z = np.rint(o.astype(np.float32) + (cc.astype(np.float32) - o) * alpha[:, :, None]).clip(0, 255).astype(np.uint8)
    return z, alpha, {"d_wall": delta, "method": "rear_guided_vfx_no_skin"}

def clothing_left_behind(o, proposed, allow):
    """Pieces of the old garment that stay visible just outside an edit window.

    A piece counts when the compositor wanted to change it clearly, the window kept it, and it has
    the same colour as what was replaced right beside it inside the window. Hands, hair and trousers
    next to a window differ in colour or barely change, and hairline slivers are ignored.
    """
    h, w = allow.shape
    lab_o, lab_p = (cv2.cvtColor(v.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB) for v in (o, proposed))
    moved = np.linalg.norm(cv2.GaussianBlur(lab_p - lab_o, (0, 0), 0.8), axis=2) > 12.0
    thick = max(5, int(round(0.003 * h)) | 1)
    pad = 2 * thick
    kept = cv2.copyMakeBorder((moved & ~allow).astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    kept = cv2.morphologyEx(kept, cv2.MORPH_OPEN, np.ones((thick, thick), np.uint8))[pad:-pad, pad:-pad]
    near = cv2.dilate(allow.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ids, _ = ndimage.label(kept, structure=np.ones((3, 3)))
    r, found = max(8, int(round(0.012 * h))), []
    for i, sl in enumerate(ndimage.find_objects(ids), 1):
        piece = ids[sl] == i
        if piece.sum() < max(30, 4e-5 * h * w) or not (piece & near[sl]).any():
            continue
        y0, y1 = max(0, sl[0].start - r), min(h, sl[0].stop + r)
        x0, x1 = max(0, sl[1].start - r), min(w, sl[1].stop + r)
        box = np.s_[y0:y1, x0:x1]
        edge = (ids[box] == i) & (cv2.dilate(allow[box].astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0)
        beside = (cv2.dilate(edge.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0) & allow[box] & moved[box]
        if beside.sum() < 30:
            continue
        if np.linalg.norm(np.median(lab_o[box][edge], 0) - np.median(lab_o[box][beside], 0)) < 10.0:
            found.append({"box": [sl[1].start, sl[0].start, sl[1].stop, sl[0].stop], "px": int(piece.sum())})
    return found

def guard_panel(o, proposed, alpha, win):
    allow, detail, feather = win
    z = np.rint(o.astype(np.float32) + (proposed.astype(np.float32) - o) * feather[:, :, None]).clip(0, 255).astype(np.uint8)
    z[~allow] = o[~allow]
    changed = (z != o).any(axis=2)
    leaks = int((changed & ~allow).sum())
    moved = int(changed.sum())
    missing = []
    ids, n = ndimage.label(detail)
    if n:
        counts = np.bincount(ids[changed], minlength=n + 1)
        missing = [i for i in range(1, n + 1) if counts[i] == 0]
    left = clothing_left_behind(o, proposed, allow) if allow.any() else []
    stat = {
        "mode": "window" if allow.any() else "freeze",
        "allowed_px": int(allow.sum()),
        "locked_px": int((~allow).sum()),
        "locked_changed_px": leaks,
        "changed_px": moved,
        "locked_bit_exact_pct": round(float((~changed)[~allow].mean() * 100.0), 6),
        "missing_detail": missing,
        "left_behind": left,
        "ok": bool(leaks == 0 and (not allow.any() or moved > 0) and not missing and not left),
    }
    return z, alpha * feather, stat
