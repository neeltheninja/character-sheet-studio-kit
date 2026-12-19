"""Sub-pixel portrait, body, rear-head, and RGBA occluder alignment routines (pure OpenCV)."""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from .layouts import studio_wall_mask, to_lab

def hybrid_diff(orig_bgr, cand_bgr, sigma=1.1, global_skin_comp=True):
    o = cv2.GaussianBlur(orig_bgr, (0, 0), sigma) if sigma > 0 else orig_bgr
    c = cv2.GaussianBlur(cand_bgr, (0, 0), sigma) if sigma > 0 else cand_bgr
    lo, lc = to_lab(o), to_lab(c)
    dl = lo - lc
    if global_skin_comp:
        raw_d = np.sqrt(dl[:, :, 0] ** 2 + dl[:, :, 1] ** 2 + dl[:, :, 2] ** 2)
        sk = (raw_d < 8.5) & (lo[:, :, 0] > 35) & (lo[:, :, 1] > 4) & (lo[:, :, 2] > 4)
        if sk.sum() > 800:
            sk_bias = np.clip(np.array([float(np.median(dl[:, :, i][sk])) for i in range(3)], dtype=np.float32), [-2.5, -2.5, -3.0], [2.5, 2.5, 3.0])
            sk_w = np.exp(-((np.hypot(lo[:, :, 1] - np.median(lo[:, :, 1][sk]), lo[:, :, 2] - np.median(lo[:, :, 2][sk])) / 10.0) ** 2))
            dl = dl - sk_bias.reshape(1, 1, 3) * sk_w[:, :, None]
    color_d = np.sqrt((0.75 * dl[:, :, 0]) ** 2 + (1.35 * dl[:, :, 1]) ** 2 + (1.35 * dl[:, :, 2]) ** 2)
    go = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gc = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    mo = np.hypot(cv2.Sobel(go, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(go, cv2.CV_32F, 0, 1, ksize=3))
    mc = np.hypot(cv2.Sobel(gc, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gc, cv2.CV_32F, 0, 1, ksize=3))
    struct_d = np.abs(mo - mc) * 35.0
    return np.maximum(color_d, 0.65 * color_d + 0.55 * struct_d), color_d

def head_alignment_score(orig_bgr, cand_bgr):
    H = orig_bgr.shape[0]
    o, c = orig_bgr[:int(0.75 * H)], cand_bgr[:int(0.75 * H)]
    fg = ~studio_wall_mask(o)
    if fg.sum() < 500:
        fg = np.ones(o.shape[:2], dtype=bool)
    return float(np.percentile(np.abs(o.astype(np.float32) - c.astype(np.float32)).mean(axis=2)[fg], 55))

def align_portrait_robust(cand_bgr, orig_bgr):
    H, W = orig_bgr.shape[:2]
    g_dst = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY))
    g_src = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(cand_bgr, cv2.COLOR_BGR2GRAY))
    head_mask = np.zeros((H, W), dtype=np.uint8)
    head_mask[:int(H * 0.78), :] = 255

    best_img = cand_bgr.copy()
    best_score = head_alignment_score(orig_bgr, best_img)
    info = {"method": "identity", "score_init": round(best_score, 3), "rms": 0.0}

    for tag, ct, mask_use in [("sift_full", 0.025, None), ("sift_head", 0.025, head_mask)]:
        sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=ct)
        k1, d1 = sift.detectAndCompute(g_dst, mask_use)
        k2, d2 = sift.detectAndCompute(g_src, mask_use)
        if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
            continue
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
        matches = flann.knnMatch(d2, d1, k=2)
        good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance]
        if len(good) < 10:
            continue
        p_src = np.float32([k2[m.queryIdx].pt for m in good])
        p_dst = np.float32([k1[m.trainIdx].pt for m in good])
        M, inl = cv2.estimateAffinePartial2D(p_src, p_dst, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=5000, refineIters=25)
        if M is None:
            continue
        inl_b = inl.ravel().astype(bool)
        sc, rot, tx, ty = float(np.hypot(M[0, 0], M[1, 0])), float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), float(M[0, 2]), float(M[1, 2])
        min_inl = 30 if H > 1000 else 16
        if int(inl_b.sum()) >= min_inl and 0.92 <= sc <= 1.08 and abs(rot) <= 3.5 and abs(tx) <= 45 and abs(ty) <= 45:
            cand_w = cv2.warpAffine(cand_bgr, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            sc_val = head_alignment_score(orig_bgr, cand_w)
            if sc_val < best_score - 0.05:
                best_img = cand_w
                best_score = sc_val
                pred = (p_src @ M[:, :2].T) + M[:, 2]
                rms = float(np.sqrt(np.mean(np.sum((pred[inl_b] - p_dst[inl_b]) ** 2, axis=1))))
                info = {"method": tag, "inliers": int(inl_b.sum()), "scale": round(sc, 5), "rot": round(rot, 3), "tx": round(tx, 2), "ty": round(ty, 2), "rms": round(rms, 3), "score": round(sc_val, 3)}

    wall = studio_wall_mask(orig_bgr)
    gA_full = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ecc_steps = []
    for ds, thresh, max_shift, max_sc_dev in [(4, 18.0, 20.0, 0.05), (2, 12.0, 6.0, 0.025), (1, 9.0, 2.5, 0.012)]:
        _, cdiff = hybrid_diff(orig_bgr, best_img, sigma=1.2)
        unch = ((cdiff < thresh) & (~wall) & (head_mask > 0)).astype(np.uint8) * 255
        unch = cv2.erode(unch, np.ones((5, 5), np.uint8), iterations=1)
        if (unch > 0).sum() < 1500:
            continue
        gW_full = cv2.cvtColor(best_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if ds > 1:
            gA = cv2.resize(gA_full, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
            gW = cv2.resize(gW_full, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
            mS = cv2.resize(unch, (W // ds, H // ds), interpolation=cv2.INTER_NEAREST)
        else:
            gA, gW, mS = gA_full, gW_full, unch
        W_ecc = np.eye(2, 3, dtype=np.float32)
        try:
            _, W_ecc = cv2.findTransformECC(gA, gW, W_ecc, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 70, 1e-5), mS, 3)
            dtx, dty = float(W_ecc[0, 2] * ds), float(W_ecc[1, 2] * ds)
            dsc = float(np.hypot(W_ecc[0, 0], W_ecc[1, 0]))
            if abs(dtx) <= max_shift and abs(dty) <= max_shift and abs(dsc - 1.0) <= max_sc_dev:
                W_full = W_ecc.copy()
                W_full[0, 2] *= ds
                W_full[1, 2] *= ds
                cand_ecc = cv2.warpAffine(best_img, W_full, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                sc_val = head_alignment_score(orig_bgr, cand_ecc)
                if sc_val < best_score - 0.02:
                    ecc_steps.append({"ds": ds, "dtx": round(dtx, 2), "dty": round(dty, 2), "dsc": round(dsc, 5), "score_drop": round(best_score - sc_val, 3)})
                    best_img = cand_ecc
                    best_score = sc_val
        except cv2.error:
            pass
    if ecc_steps:
        info["ecc"] = ecc_steps
    info["score_final"] = round(best_score, 3)
    return best_img, info

def align_body_figure_silhouette(cand_half, orig_half):
    H, W = orig_half.shape[:2]
    def fg_stats(bgr):
        fg = ~studio_wall_mask(bgr)
        fg[:, :4] = False
        fg[:, -4:] = False
        fg = ndimage.binary_closing(ndimage.binary_opening(fg, structure=np.ones((5, 5))), structure=np.ones((9, 9)))
        ys, xs = np.where(fg)
        if len(ys) < 1000:
            return None
        y_sole = float(np.percentile(ys, 99.6))
        mid = (ys > 0.15 * y_sole) & (ys < 0.85 * y_sole)
        x_cen = float(np.median(xs[mid])) if mid.sum() > 200 else float(np.median(xs))
        return y_sole, x_cen

    st_o, st_c = fg_stats(orig_half), fg_stats(cand_half)
    if st_o is None or st_c is None:
        return cand_half.copy(), {"method": "identity"}
    yo, xo = st_o
    yc, xc = st_c
    sc = float(np.clip(yo / max(yc, 1.0), 0.94, 1.06))
    tx = float(np.clip(xo - sc * xc, -35.0, 35.0))
    if abs(sc - 1.0) < 0.002 and abs(tx) < 1.5:
        return cand_half.copy(), {"method": "identity_near_exact", "y_sole_orig": round(yo, 1), "y_sole_cand": round(yc, 1)}
    M = np.array([[sc, 0.0, tx], [0.0, sc, 0.0]], dtype=np.float32)
    warped = cv2.warpAffine(cand_half, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return warped, {"method": "silhouette_sole_lock", "y_sole_orig": round(yo, 1), "y_sole_cand": round(yc, 1), "scale": round(sc, 5), "tx": round(tx, 2)}

def align_rear_fixed_context(c, o, permitted):
    """Translation-only alignment on stationary textured context outside permitted rear_head edit window."""
    fixed = cv2.dilate(permitted.astype(np.uint8), np.ones((17, 17), np.uint8)) == 0
    mask = (fixed & ~studio_wall_mask(o)).astype(np.uint8) * 255
    mask[:10, :] = 0; mask[-10:, :] = 0; mask[:, :10] = 0; mask[:, -10:] = 0
    h, w = mask.shape
    gray = lambda z: cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype(np.float32)
    a, b = gray(o), gray(c)
    edge = (np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)) > 15) & (mask > 0)
    info = {"method": "identity", "stable_edge_pixels": int(edge.sum()), "check_alignment": False}
    if np.array_equal(o[fixed], c[fixed]):
        return c, info
    if edge.sum() < 300:
        info["check_alignment"] = True
        return c, info
    def score(g):
        diff = (a - g)[edge]
        return float(np.mean(np.minimum(np.abs(diff - np.median(diff)), 45.0)))
    before = score(b)
    info["error_before"] = round(before, 3)
    if before < 1.0:
        return c, info
    try:
        cc, m = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-5), mask, 5)
        if np.isfinite(m).all() and cc >= 0.82 and np.max(np.abs(m[:, 2])) <= 10:
            z = cv2.warpAffine(c, m, (w, h), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            after = score(gray(z))
            if after + 0.15 < before:
                info.update(method="fixed_context_translation", dx=round(float(m[0, 2]), 3), dy=round(float(m[1, 2]), 3), error_after=round(after, 3), check_alignment=after > 10.0)
                return z, info
    except cv2.error:
        pass
    info["check_alignment"] = before > 10.0
    return c, info

def align_rgba_occluder_to_bgr(path, base_bgr, thresh=16, max_side=1600):
    """Registers an optional external RGBA foreground occluder shield onto base_bgr via SIFT RANSAC."""
    H, W = base_bgr.shape[:2]
    base_rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)
    arr = np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)
    oh, ow = arr.shape[:2]
    a_raw = arr[:, :, 3].astype(np.float32)
    a_clean = np.where(a_raw < thresh, 0.0, np.clip((a_raw - thresh) / max(255.0 - thresh, 1.0), 0.0, 1.0)).astype(np.float32)
    if (a_clean > 0.5).sum() < 50:
        return np.zeros((H, W), dtype=np.float32), {"mode": "empty", "ok": False}

    sb = min(1.0, max_side / max(W, H)); so = min(1.0, max_side / max(ow, oh))
    bw, bh = round(W * sb), round(H * sb); owp, ohp = round(ow * so), round(oh * so)
    bg_p = cv2.cvtColor(cv2.resize(base_rgb, (bw, bh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    og_p = cv2.cvtColor(cv2.resize(arr[:, :, :3], (owp, ohp), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    om_p = (cv2.resize(a_clean, (owp, ohp), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8) * 255
    clahe = cv2.createCLAHE(2.0, (8, 8)); sift = cv2.SIFT_create(6000)
    kB, dB = sift.detectAndCompute(clahe.apply(bg_p), None)
    kO, dO = sift.detectAndCompute(clahe.apply(og_p), om_p)
    if dB is not None and dO is not None and len(kB) >= 12 and len(kO) >= 12:
        good = [m for m, n in cv2.BFMatcher().knnMatch(dO, dB, k=2) if m.distance < 0.75 * n.distance]
        if len(good) >= 12:
            pO = np.float32([kO[m.queryIdx].pt for m in good]) / np.array([owp / ow, ohp / oh], dtype=np.float32)
            pB = np.float32([kB[m.trainIdx].pt for m in good]) / np.array([bw / W, bh / H], dtype=np.float32)
            M, inl = cv2.estimateAffinePartial2D(pO, pB, method=cv2.RANSAC, ransacReprojThreshold=4.0 / sb)
            n_inl = int(inl.sum()) if inl is not None else 0
            if M is not None and n_inl >= 12:
                wa = cv2.warpAffine(a_clean, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                wrgb = cv2.warpAffine(arr[:, :, :3], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                sol = wa > 0.7
                mae = float(np.abs(wrgb[sol].astype(np.float32) - base_rgb[sol].astype(np.float32)).mean()) if sol.sum() > 50 else 99.0
                if mae <= 28.0:
                    return np.clip(wa, 0.0, 1.0), {"mode": "sift_registered", "inliers": n_inl, "rgb_mae": round(mae, 2), "ok": True}

    a_rs = cv2.resize(a_clean, (W, H), interpolation=cv2.INTER_LINEAR)
    rgb_rs = cv2.resize(arr[:, :, :3], (W, H), interpolation=cv2.INTER_LINEAR)
    sol = a_rs > 0.7
    mae = float(np.abs(rgb_rs[sol].astype(np.float32) - base_rgb[sol].astype(np.float32)).mean()) if sol.sum() > 50 else 99.0
    if mae <= 28.0:
        return np.clip(a_rs, 0.0, 1.0), {"mode": "direct_aligned", "rgb_mae": round(mae, 2), "ok": True}
    return np.zeros((H, W), dtype=np.float32), {"mode": "rejected_misaligned", "rgb_mae": round(mae, 2), "ok": False}
