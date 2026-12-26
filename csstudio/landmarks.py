"""Sub-pixel Eye, Nose, Lip, Midline, Floor Sole & Rear-Head landmark localizer + FFT phaseCorrelate proof."""
import math
import cv2
import numpy as np
from scipy import ndimage
from .align import edge_shift
from .faces import face_count, face_points
from .layouts import scale_layout, studio_wall_mask, to_lab

def eyes_in_faces(panel_bgr, min_frac):
    """Most eyes found inside any face (front view or either profile) in this image. A real face gives 2; the back of a head gives 0."""
    n = face_count(panel_bgr, min_frac)
    if n is not None:
        return 2 if n else 0
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY))
    s = min(1.0, 420.0 / max(g.shape))
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m, best = max(20, int(min(g.shape) * min_frac)), 0
    eye = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    for name, flip in (("frontalface_alt2", False), ("frontalface_default", False), ("profileface", False), ("profileface", True)):
        q = np.ascontiguousarray(g[:, ::-1]) if flip else g
        for x, y, w, h in cv2.CascadeClassifier(cv2.data.haarcascades + f"haarcascade_{name}.xml").detectMultiScale(q, 1.05, 3, minSize=(m, m)):
            best = max(best, min(2, len(eye.detectMultiScale(q[y:y + int(h * .6), x:x + w], 1.05, 4, minSize=(max(6, int(w * .12)),) * 2))))
        if best == 2:
            break
    return best

def _refine_pupil(gray, box):
    x, y, w, h = box
    ix0, ix1 = max(0, x + int(round(w * 0.20))), min(gray.shape[1], x + int(round(w * 0.80)))
    iy0, iy1 = max(0, y + int(round(h * 0.34))), min(gray.shape[0], y + int(round(h * 0.78)))
    roi = gray[iy0:iy1, ix0:ix1].astype(np.float32)
    if roi.size < 16:
        return x + w * 0.5, y + h * 0.52
    blur = cv2.GaussianBlur(roi, (0, 0), max(1.0, min(roi.shape) * 0.06))
    bg_h = cv2.GaussianBlur(roi, (0, 0), max(3.0, roi.shape[1] * 0.26))
    dark = (bg_h - blur) + 0.55 * (float(np.percentile(blur, 85)) - blur)
    yy, xx = np.indices(roi.shape, dtype=np.float32)
    cy, cx = roi.shape[0] * 0.5, roi.shape[1] * 0.5
    rw = np.exp(-0.5 * (((xx - cx) / max(1.0, roi.shape[1] * 0.40)) ** 2 + ((yy - cy) / max(1.0, roi.shape[0] * 0.38)) ** 2))
    sc = dark * rw
    thr = float(np.percentile(sc, 88))
    m = sc >= thr
    if not m.any():
        return x + w * 0.5, y + h * 0.52
    wt = np.maximum(sc[m] - thr + 1e-4, 1e-4)
    return float((xx[m] * wt).sum() / wt.sum()) + ix0, float((yy[m] * wt).sum() / wt.sum()) + iy0

def detect_face_levels(panel_bgr, panel_name, x0_off, y0_off):
    H, W = panel_bgr.shape[:2]
    f = face_points(panel_bgr, strict=True)
    if f is not None:  # glasses, beards, children and turned heads included
        (lx, ly), (rx, ry), (nx, ny), a, b = f["points"]
        x, y, w, h = (int(round(v)) for v in f["box"])
        return {
            "panel": panel_name, "role": "face", "method": "yunet", "panel_rect": [x0_off, y0_off, x0_off + W, y0_off + H],
            "face_box": [x0_off + x, y0_off + y, x0_off + x + w, y0_off + y + h],
            "eye_L": [round(float(x0_off + lx), 2), round(float(y0_off + ly), 2)], "eye_R": [round(float(x0_off + rx), 2), round(float(y0_off + ry), 2)],
            "eye_level_y": round(float(y0_off + (ly + ry) / 2), 2), "ipd_px": round(f["ipd"], 2), "eye_tilt_deg": round(f["tilt_deg"], 3),
            "nose_level_y": round(float(y0_off + ny), 2), "nose_mid_x": round(float(x0_off + nx), 2), "lip_level_y": round(float(y0_off + (a[1] + b[1]) / 2), 2),
        }
    gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    lab = to_lab(panel_bgr)

    face_box = None
    scale = min(1.0, 640.0 / max(W, H))
    gs = cv2.resize(clahe, (max(20, int(round(W * scale))), max(20, int(round(H * scale)))), interpolation=cv2.INTER_AREA)
    for cname in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        cc = cv2.CascadeClassifier(cv2.data.haarcascades + cname)
        faces = cc.detectMultiScale(gs, scaleFactor=1.05, minNeighbors=3, minSize=(int(gs.shape[1] * 0.20), int(gs.shape[1] * 0.20)))
        if len(faces):
            fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            face_box = (int(round(fx / scale)), int(round(fy / scale)), int(round(fw / scale)), int(round(fh / scale)))
            break

    if face_box is None:
        wall = studio_wall_mask(panel_bgr)
        skin = (~wall) & (lab[:, :, 1] > 4.0) & (lab[:, :, 2] > 4.0) & (lab[:, :, 0] > 18.0) & (lab[:, :, 0] < 88.0)
        skin[int(H * 0.85):, :] = False
        ys, xs = np.where(skin)
        if len(xs) > 400:
            x0, x1 = int(np.percentile(xs, 5)), int(np.percentile(xs, 95))
            y0, y1 = int(np.percentile(ys, 3)), int(np.percentile(ys, 97))
            face_box = (x0, y0, max(40, x1 - x0), max(40, y1 - y0))
        else:
            face_box = (int(W * 0.20), int(H * 0.15), int(W * 0.60), int(H * 0.60))

    fx, fy, fw, fh = face_box
    eb_y0, eb_y1 = max(0, fy + int(round(fh * 0.18))), min(H, fy + int(round(fh * 0.56)))
    eb_x0, eb_x1 = max(0, fx + int(round(fw * 0.04))), min(W, fx + int(round(fw * 0.96)))
    eb_g = clahe[eb_y0:eb_y1, eb_x0:eb_x1]
    eb_s = min(1.0, 500.0 / max(1, eb_g.shape[1]))
    eb_gs = cv2.resize(eb_g, (max(20, int(round(eb_g.shape[1] * eb_s))), max(20, int(round(eb_g.shape[0] * eb_s)))), interpolation=cv2.INTER_AREA)

    eye_cands = []
    for ename in ("haarcascade_eye.xml", "haarcascade_eye_tree_eyeglasses.xml"):
        ec = cv2.CascadeClassifier(cv2.data.haarcascades + ename)
        dets = ec.detectMultiScale(eb_gs, scaleFactor=1.05, minNeighbors=3, minSize=(int(eb_gs.shape[1] * 0.10), int(eb_gs.shape[1] * 0.08)))
        for (ex, ey, ew, eh) in dets:
            gx, gy, gw, gh = eb_x0 + int(round(ex / eb_s)), eb_y0 + int(round(ey / eb_s)), int(round(ew / eb_s)), int(round(eh / eb_s))
            if gw <= fw * 0.42 and gh <= fh * 0.30:
                eye_cands.append((gx, gy, gw, gh))
        if len(eye_cands) >= 2:
            break

    dedup = []
    for b in sorted(eye_cands, key=lambda r: r[2] * r[3], reverse=True):
        cx, cy = b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
        if all(math.hypot(cx - (d[0] + d[2] * 0.5), cy - (d[1] + d[3] * 0.5)) > fw * 0.14 for d in dedup):
            dedup.append(b)

    eye_L = eye_R = None
    best_sc = -1e9
    for i in range(len(dedup)):
        for j in range(i + 1, len(dedup)):
            b1, b2 = (dedup[i], dedup[j]) if dedup[i][0] < dedup[j][0] else (dedup[j], dedup[i])
            c1x, c1y = b1[0] + b1[2] * 0.5, b1[1] + b1[3] * 0.5
            c2x, c2y = b2[0] + b2[2] * 0.5, b2[1] + b2[3] * 0.5
            dx, dy = c2x - c1x, abs(c2y - c1y)
            if dx < fw * 0.20 or dx > fw * 0.68 or dy > fw * 0.14:
                continue
            myf = ((c1y + c2y) * 0.5 - fy) / max(1.0, fh)
            sc = -abs(myf - 0.38) * 3.0 - (dy / max(1.0, dx)) * 4.0 - abs(dx / max(1.0, fw) - 0.44) * 1.5
            if sc > best_sc:
                best_sc = sc
                eye_L, eye_R = b1, b2

    if eye_L is not None and eye_R is not None:
        lx, ly = _refine_pupil(gray, eye_L)
        rx, ry = _refine_pupil(gray, eye_R)
        method = "haar_pupil_refined"
    else:
        band = gray[eb_y0:eb_y1, eb_x0:eb_x1].astype(np.float32)
        gy_b = np.abs(cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3))
        prof = ndimage.gaussian_filter1d(gy_b.mean(axis=1) + 0.4 * (np.percentile(band, 80) - band.mean(axis=1)), sigma=max(2.0, fh * 0.02))
        ly = ry = float(eb_y0 + int(np.argmax(prof)))
        lx, rx = float(fx + fw * 0.30), float(fx + fw * 0.70)
        method = "gradient_band_fallback"

    eye_y = 0.5 * (ly + ry)
    ipd = float(math.hypot(rx - lx, ry - ly))
    tilt_deg = float(math.degrees(math.atan2(ry - ly, max(1.0, rx - lx))))
    nose_cx = 0.7 * (0.5 * (lx + rx)) + 0.3 * (fx + fw * 0.5)

    ny0, ny1 = max(0, int(round(eye_y + 0.38 * ipd))), min(H, int(round(eye_y + 0.92 * ipd)))
    nx0, nx1 = max(0, int(round(nose_cx - 0.38 * ipd))), min(W, int(round(nose_cx + 0.38 * ipd)))
    n_L = lab[ny0:ny1, nx0:nx1, 0]
    if n_L.shape[0] >= 8 and n_L.shape[1] >= 8:
        n_s = cv2.GaussianBlur(n_L, (0, 0), max(1.0, ipd * 0.015))
        dL = cv2.Sobel(n_s, cv2.CV_32F, 0, 1, ksize=3)
        norm01 = lambda a: (a - a.min()) / max(1e-4, a.max() - a.min())
        yy = np.arange(n_L.shape[0], dtype=np.float32) + ny0
        prior = np.exp(-0.5 * (((yy - (eye_y + 0.64 * ipd)) / max(4.0, 0.16 * ipd)) ** 2))
        n_sc = ndimage.gaussian_filter1d((0.45 * norm01(np.maximum(-dL, 0).mean(axis=1)) + 0.35 * norm01(-np.percentile(n_s, 25, axis=1)) + 0.20 * norm01(np.percentile(n_s, 80, axis=1) - np.percentile(n_s, 20, axis=1))) * prior, sigma=max(1.2, ipd * 0.012))
        nose_y = float(ny0 + np.argmax(n_sc))
        nb = n_s[max(0, int(nose_y - ny0) - 4):min(n_L.shape[0], int(nose_y - ny0) + 5), :]
        if nb.size:
            cd = np.maximum(nb.max() - nb.mean(axis=0) - np.percentile(nb.max() - nb.mean(axis=0), 50), 0)
            if cd.sum() > 0:
                nose_cx = nx0 + float((np.arange(nb.shape[1]) * cd).sum() / cd.sum())
    else:
        nose_y = eye_y + 0.64 * ipd
    if panel_name == "center" and method == "haar_pupil_refined":  # straight-on: the nose sits between the eyes, whatever the light does
        nose_cx = float(np.clip(nose_cx, 0.5 * (lx + rx) - 0.05 * ipd, 0.5 * (lx + rx) + 0.05 * ipd))

    ly0, ly1 = max(0, int(round(nose_y + 0.22 * ipd))), min(H, int(round(nose_y + 0.72 * ipd)))
    lx0, lx1 = max(0, int(round(nose_cx - 0.50 * ipd))), min(W, int(round(nose_cx + 0.50 * ipd)))
    m_L, m_a = lab[ly0:ly1, lx0:lx1, 0], lab[ly0:ly1, lx0:lx1, 1]
    if m_L.shape[0] >= 10 and m_L.shape[1] >= 8:
        mLs = cv2.GaussianBlur(m_L, (0, 0), max(0.8, ipd * 0.01))
        mas = cv2.GaussianBlur(m_a, (0, 0), max(1.2, ipd * 0.018))
        c0, c1 = int(mLs.shape[1] * 0.2), max(int(mLs.shape[1] * 0.8), int(mLs.shape[1] * 0.2) + 1)
        Lp = np.median(mLs[:, c0:c1], axis=1)
        ap_v = np.median(mas[:, c0:c1], axis=1)
        rad = max(3, int(round(ipd * 0.065)))
        val = np.zeros(m_L.shape[0], dtype=np.float32)
        for r in range(rad, m_L.shape[0] - rad):
            ab = float(np.max(Lp[max(0, r - rad * 2):max(1, r - 1)]))
            bl = float(np.max(Lp[min(m_L.shape[0] - 1, r + 2):min(m_L.shape[0], r + rad * 2 + 1)]))
            vd = min(ab - Lp[r], bl - Lp[r]) + 0.35 * ((ab + bl) * 0.5 - Lp[r])
            al = float(np.mean(ap_v[max(0, r - rad):min(m_L.shape[0], r + rad + 1)]))
            val[r] = max(0.0, vd) * max(0.2, (al - float(np.percentile(ap_v, 15)) + 4.0) / 10.0)
        yy = np.arange(m_L.shape[0], dtype=np.float32) + ly0
        prior = np.exp(-0.5 * (((yy - (nose_y + 0.43 * ipd)) / max(4.0, 0.14 * ipd)) ** 2))
        l_sc = ndimage.gaussian_filter1d(val * prior, sigma=max(0.8, ipd * 0.008))
        lip_y = float(ly0 + np.argmax(l_sc)) if l_sc.max() > 0 else nose_y + 0.43 * ipd
    else:
        lip_y = nose_y + 0.43 * ipd

    return {
        "panel": panel_name, "role": "face", "method": method,
        "panel_rect": [x0_off, y0_off, x0_off + W, y0_off + H],
        "face_box": [x0_off + fx, y0_off + fy, x0_off + fx + fw, y0_off + fy + fh],
        "eye_L": [round(x0_off + lx, 2), round(y0_off + ly, 2)],
        "eye_R": [round(x0_off + rx, 2), round(y0_off + ry, 2)],
        "eye_level_y": round(y0_off + eye_y, 2),
        "ipd_px": round(ipd, 2), "eye_tilt_deg": round(tilt_deg, 3),
        "nose_level_y": round(y0_off + nose_y, 2), "nose_mid_x": round(x0_off + nose_cx, 2),
        "lip_level_y": round(y0_off + lip_y, 2),
    }

def detect_rear_head_levels(panel_bgr, x0_off, y0_off):
    H, W = panel_bgr.shape[:2]
    fg = ndimage.binary_opening(~studio_wall_mask(panel_bgr), structure=np.ones((5, 5)))
    ys, xs = np.where(fg)
    if len(ys) < 500:
        return {"panel": "rear_head", "role": "posterior_180", "panel_rect": [x0_off, y0_off, x0_off + W, y0_off + H],
                "crown_y": round(y0_off + H * 0.08, 2), "shoulder_y": round(y0_off + H * 0.82, 2), "occiput_mid_x": round(x0_off + W * 0.5, 2)}
    crown_y = float(np.percentile(ys, 0.5))
    widths = fg.sum(axis=1)
    ls = int(H * 0.58)
    sh = np.where(widths[ls:] > W * 0.65)[0]
    shoulder_y = float(ls + sh[0]) if len(sh) else float(H * 0.84)
    hm = fg.copy()
    hm[int(shoulder_y):, :] = False
    _, hxs = np.where(hm)
    occ_x = float(np.median(hxs)) if len(hxs) else W * 0.5
    return {"panel": "rear_head", "role": "posterior_180", "panel_rect": [x0_off, y0_off, x0_off + W, y0_off + H],
            "crown_y": round(y0_off + crown_y, 2), "shoulder_y": round(y0_off + shoulder_y, 2), "occiput_mid_x": round(x0_off + occ_x, 2)}

def detect_body_levels(panel_bgr, name, x0_off, y0_off):
    H, W = panel_bgr.shape[:2]
    fg = ~studio_wall_mask(panel_bgr)
    fg[:, :4] = False; fg[:, -4:] = False
    fg = ndimage.binary_closing(ndimage.binary_opening(fg, structure=np.ones((5, 5))), structure=np.ones((9, 9)))
    ys, xs = np.where(fg)
    if len(ys) < 1000:
        return {"panel": name, "panel_rect": [x0_off, y0_off, x0_off + W, y0_off + H], "neck_crop_y": 0, "sole_y": round(H * 0.90, 1), "center_x": round(x0_off + W * 0.5, 1)}
    y_sole = float(np.percentile(ys, 99.6))
    mid = (ys > 0.15 * y_sole) & (ys < 0.85 * y_sole)
    x_cen = float(np.median(xs[mid])) if mid.sum() > 200 else float(np.median(xs))
    return {"panel": name, "panel_rect": [x0_off, y0_off, x0_off + W, y0_off + H], "neck_crop_y": 0, "sole_y": round(y0_off + y_sole, 1), "center_x": round(x0_off + x_cen, 1)}

def measure_sheet_landmarks(im_bgr, layout, cfg=None):
    H, W = im_bgr.shape[:2]
    cfg = cfg or scale_layout(layout, W, H)
    faces = {}
    for pk, (x0, y0, x1, y1) in cfg["portraits"].items():
        if pk == "rear_head":
            faces[pk] = detect_rear_head_levels(im_bgr[y0:y1, x0:x1], x0, y0)
        else:
            faces[pk] = detect_face_levels(im_bgr[y0:y1, x0:x1], pk, x0, y0)
    bodies = {bk: detect_body_levels(im_bgr[y0:y1, x0:x1], bk, x0, y0) for bk, (x0, y0, x1, y1) in cfg["body_halves"].items()}
    return {"portraits": faces, "bodies": bodies}

def probe_band_proof(orig_bgr, test_bgr, box):
    H, W = orig_bgr.shape[:2]
    x0, y0, x1, y1 = max(0, int(round(box[0]))), max(0, int(round(box[1]))), min(W, int(round(box[2]))), min(H, int(round(box[3])))
    if x1 - x0 < 12 or y1 - y0 < 12:
        return {"box": [x0, y0, x1, y1], "dx_px": 0.0, "dy_px": 0.0, "bit_exact_pct": 100.0, "max_rgb_diff": 0, "mean_dE": 0.0, "changed_px": 0, "total_px": 0, "status": "bit_exact"}
    po, pt = orig_bgr[y0:y1, x0:x1], test_bgr[y0:y1, x0:x1]
    diff = np.abs(po.astype(np.int16) - pt.astype(np.int16))
    eq = (diff == 0).all(axis=2)
    max_d = int(diff.max()); ch_px = int((~eq).sum()); tot_px = int(eq.size)
    be_pct = round(float(eq.mean() * 100.0), 3)
    if max_d == 0:
        return {"box": [x0, y0, x1, y1], "dx_px": 0.0, "dy_px": 0.0, "bit_exact_pct": 100.0, "max_rgb_diff": 0, "mean_dE": 0.0, "changed_px": 0, "total_px": tot_px, "status": "bit_exact"}
    lo, lt = to_lab(po), to_lab(pt)
    mean_de = round(float(np.sqrt(((lo - lt) ** 2).sum(axis=2)).mean()), 3)
    go = cv2.cvtColor(po, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gt = cv2.cvtColor(pt, cv2.COLOR_BGR2GRAY).astype(np.float64)
    win = cv2.createHanningWindow((go.shape[1], go.shape[0]), cv2.CV_64F)
    (dx, dy), _ = cv2.phaseCorrelate(go, gt, win)
    dx, dy = round(float(dx), 2), round(float(dy), 2)
    status = "edited_or_occluded" if (be_pct < 85.0 and mean_de > 3.5) else ("bit_exact" if max_d == 0 else "shifted_or_touched")
    return {"box": [x0, y0, x1, y1], "dx_px": dx, "dy_px": dy, "bit_exact_pct": be_pct, "max_rgb_diff": max_d, "mean_dE": mean_de, "changed_px": ch_px, "total_px": tot_px, "status": status}

def measure_landmark_proof(orig_bgr, out_bgr, cand_bgr, layout, cfg=None):
    H, W = orig_bgr.shape[:2]
    cfg = cfg or scale_layout(layout, W, H)
    res = {"portraits": {}, "bodies": {}}
    for pk, (x0, y0, x1, y1) in cfg["portraits"].items():
        if pk == "rear_head":
            rh = detect_rear_head_levels(orig_bgr[y0:y1, x0:x1], x0, y0)
            pw, ph = x1 - x0, y1 - y0
            pad_x = int(round(pw * 0.14)); h_band = int(round(ph * 0.22))
            cbox = [x0 + pad_x, max(y0, rh["crown_y"] - 10), x1 - pad_x, min(y1, rh["crown_y"] + h_band)]
            rh["crown_proof"] = probe_band_proof(orig_bgr, out_bgr, cbox)
            rh["raw_crown_proof"] = probe_band_proof(orig_bgr, cand_bgr, cbox)
            res["portraits"]["rear_head"] = rh
            continue
        lm = detect_face_levels(orig_bgr[y0:y1, x0:x1], pk, x0, y0)
        ipd = max(30.0, lm["ipd_px"])
        lx, ly = lm["eye_L"]; rx, ry = lm["eye_R"]
        ey, ny, lpy, nx = lm["eye_level_y"], lm["nose_level_y"], lm["lip_level_y"], lm["nose_mid_x"]
        eye_box = [min(lx, rx) - 0.32 * ipd, ey - 0.16 * ipd, max(lx, rx) + 0.32 * ipd, ey + 0.16 * ipd]
        nose_box = [nx - 0.36 * ipd, ny - 0.18 * ipd, nx + 0.36 * ipd, ny + 0.14 * ipd]
        lip_box = [nx - 0.44 * ipd, lpy - 0.15 * ipd, nx + 0.44 * ipd, lpy + 0.17 * ipd]
        lm["locked"] = {
            "eye_level": probe_band_proof(orig_bgr, out_bgr, eye_box),
            "nose_level": probe_band_proof(orig_bgr, out_bgr, nose_box),
            "lip_level": probe_band_proof(orig_bgr, out_bgr, lip_box),
        }
        lm["raw"] = {
            "eye_level": probe_band_proof(orig_bgr, cand_bgr, eye_box),
            "nose_level": probe_band_proof(orig_bgr, cand_bgr, nose_box),
            "lip_level": probe_band_proof(orig_bgr, cand_bgr, lip_box),
        }
        res["portraits"][pk] = lm

    for bk, (sx0, sy0, sx1, sy1) in cfg["body_halves"].items():
        bo = detect_body_levels(orig_bgr[sy0:sy1, sx0:sx1], bk, sx0, sy0)
        # drift is read from the shoes and lower legs themselves: the lowest dark pixel is often only a contact shadow
        feet = np.s_[sy0 + int(0.80 * (sy1 - sy0)):sy1, sx0:sx1]
        locked, raw = (round(edge_shift(orig_bgr[feet], z[feet], sy1 - sy0)[1], 1) + 0.0 for z in (out_bgr, cand_bgr))
        res["bodies"][bk] = {
            "panel": bk, "panel_rect": [sx0, sy0, sx1, sy1], "neck_crop_y": 0,
            "sole_y_orig": bo["sole_y"], "sole_y_locked": round(bo["sole_y"] + locked, 1), "sole_y_raw": round(bo["sole_y"] + raw, 1),
            "sole_drift_locked_px": locked, "sole_drift_raw_px": raw,
            "center_x": bo["center_x"],
        }
    return res
