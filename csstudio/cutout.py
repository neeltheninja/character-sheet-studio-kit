"""External dress/accessory reference isolation (zero extra model calls; pure CPU GrabCut fallback)."""
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

def run_cutout(src, out_rgba, preview_jpg, mode="neck_crop", top_frac=0.17, threshold=22.0, alpha_thresh=16, match_aspect=None):
    im_raw = Image.open(src)
    has_alpha = "A" in im_raw.getbands()
    if mode == "legacy_3view":
        W0, H0 = im_raw.size; im_raw = im_raw.crop((0, int(round(H0 * 0.03)), int(round(W0 * 0.495)), H0))
    elif mode == "neck_crop":
        W0, H0 = im_raw.size; im_raw = im_raw.crop((0, int(round(H0 * top_frac)), W0, H0))

    rgba = np.asarray(im_raw.convert("RGBA"), dtype=np.uint8).copy()
    arr = rgba[:, :, :3].astype(np.float32); h, w = arr.shape[:2]
    border = np.concatenate([arr[0:6, :].reshape(-1, 3), arr[-6:, :].reshape(-1, 3), arr[:, 0:6].reshape(-1, 3), arr[:, -6:].reshape(-1, 3)], axis=0)
    border_std = float(border.std(axis=0).mean())

    mode_used = mode
    if mode_used == "auto":
        mode_used = "scrub_rgba" if (has_alpha and int(rgba[:, :, 3].min()) < 250) else "flat_lay"

    if mode_used == "scrub_rgba":
        a = rgba[:, :, 3].astype(np.float32); t = float(alpha_thresh)
        alpha = np.rint(np.where(a < t, 0.0, np.clip((a - t) / max(255.0 - t, 1.0) * 255.0, 0.0, 255.0))).astype(np.uint8)
        ys, xs = np.where(alpha >= 16)
        if xs.size:
            pad = 12; x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
            x1, y1 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)
            arr, alpha = arr[y0:y1, x0:x1], alpha[y0:y1, x0:x1]; h, w = alpha.shape
    elif border_std >= 14.0:
        mask = np.zeros((h, w), np.uint8); bgd = np.zeros((1, 65), np.float64); fgd = np.zeros((1, 65), np.float64)
        rect = (max(1, int(w * 0.04)), max(1, int(h * 0.04)), max(2, int(w * 0.92)), max(2, int(h * 0.92)))
        cv2.grabCut(cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR), mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
        alpha = np.clip(ndimage.gaussian_filter(fg.astype(np.float32), sigma=0.8) * 255.0, 0, 255).astype(np.uint8)
        alpha[ndimage.binary_erosion(fg, iterations=2)] = 255; alpha[ndimage.binary_erosion(~fg, iterations=2)] = 0
        mode_used = f"{mode_used}_grabcut"
    else:
        cand = np.linalg.norm(arr - np.median(border, axis=0).reshape(1, 1, 3), axis=2) < threshold
        seeds = np.zeros((h, w), dtype=bool); seeds[0, :] = cand[0, :]; seeds[-1, :] = cand[-1, :]; seeds[:, 0] = cand[:, 0]; seeds[:, -1] = cand[:, -1]
        lbl, _ = ndimage.label(cand); sl = np.unique(lbl[seeds])
        fg = ~np.isin(lbl, sl[sl > 0])
        alpha = np.clip(ndimage.gaussian_filter(fg.astype(np.float32), sigma=0.7) * 255.0, 0, 255).astype(np.uint8)
        alpha[ndimage.binary_erosion(fg, iterations=2)] = 255; alpha[ndimage.binary_erosion(~fg, iterations=2)] = 0

    if match_aspect:
        ar = float(match_aspect) if "x" not in str(match_aspect) else (float(str(match_aspect).split("x")[0]) / float(str(match_aspect).split("x")[1]))
        nw, nh = (w, round(w / ar)) if (w / max(h, 1)) > ar else (round(h * ar), h)
        canvas = np.zeros((nh, nw, 4), dtype=np.uint8); oy, ox = (nh - h) // 2, (nw - w) // 2
        canvas[oy:oy + h, ox:ox + w, :3] = arr.astype(np.uint8); canvas[oy:oy + h, ox:ox + w, 3] = alpha
        arr, alpha, h, w = canvas[:, :, :3].astype(np.float32), canvas[:, :, 3], nh, nw

    Image.fromarray(np.dstack([arr.astype(np.uint8), alpha]), mode="RGBA").save(out_rgba, compress_level=1)
    fg_px = arr[alpha > 200]
    dom_hex = "#{:02X}{:02X}{:02X}".format(*(int(round(v)) for v in np.median(fg_px, axis=0))) if len(fg_px) else "#808080"
    if preview_jpg:
        yy, xx = np.indices((h, w))
        chk = np.where((((yy // 20) + (xx // 20)) % 2)[:, :, None] == 0, 210, 175).astype(np.float32)
        af = alpha[:, :, None].astype(np.float32) / 255.0
        Image.fromarray((arr * af + chk * (1 - af)).astype(np.uint8)).save(preview_jpg, quality=90)
    return {"out": str(out_rgba), "mode": mode_used, "size": [w, h], "border_std": round(border_std, 2),
            "transparent_pct": round(float((alpha == 0).mean() * 100.0), 1), "dominant_hex": dom_hex}
