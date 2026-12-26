"""One standing figure on a wall: its mask, its true sole line, and the measurements of a body reference."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from .faces import face_points
from .joins import measure_joins
from .layouts import H0, scale_layout, to_lab

FEET = .13    # the lowest part of the figure, where floor shadow and shoes meet
CRISP = 2.2   # Lab units per pixel at 1590 px height: shoes and hems have edges like this, soft floor shadows do not


def crisp_edges(q):
    g = np.stack([cv2.GaussianBlur(q[..., i], (0, 0), 1.2) for i in range(3)], 2)
    return np.sqrt((cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8) ** 2).sum(2)) > CRISP


def drop_floor_shadow(q, m):
    """Cut the mask at the lowest crisp edge. A contact shadow fades out; a shoe, even a cut one, has a hard outline."""
    H, W = m.shape
    low = int(np.percentile(np.where(m)[0], 99.6))
    z0 = max(0, low - int(FEET * H))
    hard = crisp_edges(q[z0:]) & ndi.binary_dilation(m[z0:], iterations=3)
    lb, n = ndi.label(hard, np.ones((3, 3)))
    if n:  # specks of grain are not edges
        size = ndi.sum(hard, lb, range(1, n + 1))
        hard = np.isin(lb, 1 + np.where(size >= max(8, .02 * W))[0])
    rows = np.where(hard.sum(1) >= max(2, .004 * W))[0]
    if not len(rows):
        return m
    m = m.copy()
    sole = z0 + int(rows[-1]) + 1
    m[min(H, sole + 1):] = False
    cols = np.where(hard.any(0))[0]
    m[z0:, :max(0, cols[0] - 4)] = False
    m[z0:, cols[-1] + 5:] = False
    return m


def figure_mask(q, kit=False):
    """One body panel (Lab) -> the figure. The wall is read row by row from both sides, so a grey coat on a grey wall is still found."""
    H, colw = q.shape[:2]
    e = max(6, colw // 50)
    side = lambda a: ndi.median_filter(np.median(a, 1), size=(31, 1), mode="nearest")[:, None]
    k = np.linspace(0, 1, colw, dtype=np.float32)[None, :, None]
    d = np.linalg.norm(q - (side(q[:, 3:3 + e]) * (1 - k) + side(q[:, -3 - e:-3]) * k), axis=2)

    def clean(m):
        m = np.pad(m, 8, mode="edge")  # so a figure cut by an edge still measures as touching it
        m = ndi.binary_closing(ndi.binary_opening(m, iterations=2), iterations=5)[8:-8, 8:-8]
        lb, n = ndi.label(np.pad(m, ((4, 0), (0, 0)), mode="edge"))
        if n == 0:
            return None
        area = ndi.sum(lb > 0, lb, range(1, n + 1))
        keep = [i + 1 for i in range(n) if area[i] > .02 * area.max()] if kit else [1 + int(np.argmax(area))]
        return ndi.binary_fill_holes(np.isin(lb, keep))[4:]
    strong = clean(d > 13)
    if strong is None or strong.sum() < .02 * strong.size:
        return None
    feet = int(np.percentile(np.where(strong)[0], 99.6)) - int(FEET * H)
    low = np.arange(H)[:, None] >= feet
    m = clean(np.where(low, (d > 13) | ((d > 6.5) & ndi.binary_dilation(crisp_edges(q), iterations=4)), d > 6.5))
    return drop_floor_shadow(q, m) if m is not None and m.any() else None


def reference_mask(im):
    """A reference photo or cut-out -> (mask, how). Transparent PNG, plain wall, or any background."""
    if im.ndim == 3 and im.shape[2] == 4 and im[..., 3].min() < 10:
        return im[..., 3] > 127, "alpha"
    bgr = im[..., :3]
    lab = to_lab(bgr)
    e = max(6, bgr.shape[1] // 40)
    rough = [float(np.median(np.abs(s - np.median(s, 1, keepdims=True)))) for s in (lab[:, :e], lab[:, -e:])]
    drift = [float(np.abs(np.diff(np.median(s[..., 0], 1)[::max(1, len(s) // 60)])).max()) for s in (lab[:, :e], lab[:, -e:])]
    if max(rough) < 3 and max(drift) < 14:
        m = figure_mask(lab, True)
        if m is not None:
            return m, "plain wall"
    h, w = bgr.shape[:2]
    s = min(1.0, 700 / max(h, w))
    z = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = np.zeros(z.shape[:2], np.uint8)
    cv2.grabCut(z, g, (int(.05 * z.shape[1]), 1, int(.90 * z.shape[1]), z.shape[0] - 2), np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_RECT)
    m = ndi.binary_opening((g == 1) | (g == 3), iterations=2)
    lb, n = ndi.label(m)
    if n:
        m = ndi.binary_fill_holes(lb == 1 + int(np.argmax(ndi.sum(m, lb, range(1, n + 1)))))
    return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0, "busy background"


def measure_figure(im, chin=None):
    """A standing figure -> outline and widths in units of chin-to-sole height, from the chin (0) down to the soles (1)."""
    s = min(1.0, H0 / im.shape[0])
    if s < 1:
        im, chin = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), None if chin is None else chin * s
    H, W = im.shape[:2]
    m, how = reference_mask(im)
    warn = []
    if not m.any():
        raise ValueError("no figure found in the body reference")
    if how == "plain wall":  # wall shading beside a trouser leg is weak; cloth is not
        lab = to_lab(im[..., :3])
        e = max(6, W // 50)
        wall = (np.median(lab[:, 3:3 + e], 1, keepdims=True) + np.median(lab[:, -3 - e:-3], 1, keepdims=True)) / 2
        sure = ndi.binary_dilation(ndi.binary_opening((np.linalg.norm(lab - wall, axis=2) > 14) & m, iterations=2), iterations=max(3, W // 90))
        if (m & sure).sum() > .80 * m.sum():
            m = ndi.binary_fill_holes(ndi.binary_opening(m & sure, iterations=3))
    ys, xs = np.where(m)
    f = face_points(im[..., :3].copy())
    if f is not None and f["box"][2] > .55 * W:
        raise ValueError("this is a close-up, not a body reference")
    if chin is None:
        if f is not None:
            chin = f["chin_y"]
        elif ys.min() <= .012 * H:
            chin = float(ys.min())
        else:
            raise ValueError("the head is visible but no face was found (a back view?): pass --chin with the chin line in pixels")
    sole = float(np.percentile(ys, 99.9))
    if sole > .994 * H:
        warn.append("the feet are cut or touch the bottom edge: use a reference that shows the shoes, or a preset")
    if xs.min() <= 1 or xs.max() >= W - 2:
        warn.append("the figure is cut by a side edge")
    if how == "busy background":
        warn.append("busy background: view the outline before using it")
    high = sole - chin
    if high < .35 * H:
        warn.append("the figure is small in this picture; measurements are coarse")
    b = m[int(chin):int(sole) + 1]
    mids = [(r[0] + r[-1]) / 2 for r in (np.where(v)[0] for v in b[int(.05 * high):int(.45 * high)]) if len(r)]
    axis = float(np.median(mids))
    row = lambda t: b[min(len(b) - 1, int(t * high))]
    width = lambda t: float(np.ptp(np.where(row(t))[0]) / high) if row(t).any() else 0.0
    lines, tree = cv2.findContours(cv2.copyMakeBorder(b.astype(np.uint8), 0, 0, 1, 1, cv2.BORDER_CONSTANT), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    shapes = [dict(hole=bool(tree[0][i][3] >= 0), pts=[[round(float((x - 1 - axis) / high), 4), round(float(y / high), 4)] for x, y in cv2.approxPolyDP(c, .0018 * high, True)[:, 0]])
              for i, c in enumerate(lines) if cv2.contourArea(c) > .0012 * high * high]
    bx = np.where(b.any(0))[0]
    chest, reach = width(.11), max(width(t) for t in np.linspace(.2, .5, 13))
    if chest and reach > 2.1 * chest:
        warn.append("the arms are held away from the body or something is held out: the relaxed pose will be narrower")
    return dict(outline_wh=round(float((bx[-1] - bx[0]) / high), 4), left=round(float((axis - bx[0]) / high), 4), right=round(float((bx[-1] - axis) / high), 4),
                widths={f"{t:.2f}": round(width(t), 4) for t in (.01, .05, .11, .2, .3, .4, .5, .6, .7, .8, .9)}, shapes=shapes, background=how,
                chin_px=round(chin / s, 1), sole_px=round(sole / s, 1), axis_px=round(axis / s, 1), head_cut=bool(f is None and ys.min() <= .012 * H), warnings=warn)


def pad_like(ref_path, like_path, out_path, height=900):
    """Put a reference, whole and unstretched, on a plain grey canvas of the parent sheet's shape. The image tool keeps a 21:9 sheet's shape only when every
    input has that same shape and a size on record."""
    ref, like = cv2.imread(str(ref_path), cv2.IMREAD_UNCHANGED), cv2.imread(str(like_path))
    if ref is None or like is None:
        raise FileNotFoundError(f"cannot read {ref_path if ref is None else like_path}")
    if ref.ndim == 2:
        ref = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)
    H, W = height, round(height * like.shape[1] / like.shape[0])
    k = min(H / ref.shape[0], W / ref.shape[1])
    q = cv2.resize(ref, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)[:H, :W]
    out = np.full((H, W, 3), 128, np.uint8)
    y, x = (H - q.shape[0]) // 2, (W - q.shape[1]) // 2
    a = q[..., 3:].astype(np.float32) / 255 if q.shape[2] == 4 else 1.0
    z = out[y:y + q.shape[0], x:x + q.shape[1]]
    out[y:y + q.shape[0], x:x + q.shape[1]] = (q[..., :3] * a + z * (1 - a)).astype(np.uint8)
    cv2.imwrite(str(out_path), out)
    return dict(out=str(out_path), width=W, height=H)


def sheet_layout_of(im):
    """Which character sheet this is, or None for an ordinary photo."""
    from .faces import find_faces
    H, W = im.shape[:2]
    if not 1.6 <= W / H <= 2.45:
        return None
    big = [f for f in find_faces(im, .85, 900) if f[2] > .10 * H]
    if not big or min(f[0] for f in big) < .30 * W:
        return None
    side = [f for f in big if f[0] + f[2] / 2 > .78 * W and f[2] < .7 * big[0][2]]
    return "5view" if len(side) >= 2 else "5view-rear" if side else "3view"


def measure_reference(path, out, rear=None, chin=None, kind="auto", crops=None):
    """Body reference (photo, cut-out or an older character sheet) -> report for fit-guide, and one single-figure crop per view."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"cannot read body reference: {path}")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    lay = sheet_layout_of(im[..., :3].copy()) if kind == "auto" else None if kind == "photo" else kind
    views, face = {}, None
    if lay:
        H, W = im.shape[:2]
        cfg = scale_layout(lay, W, H, measure_joins(im[..., :3], lay)["joins"])
        for k, (x0, y0, x1, y1) in cfg["body_halves"].items():
            views[k] = im[y0:y1, x0:x1]
        x0, y0, x1, y1 = cfg["portraits"]["center"]
        face = im[y0:y1, x0:x1, :3]
    else:
        views["front"] = im
    if rear:
        views["rear"] = cv2.imread(str(rear), cv2.IMREAD_UNCHANGED)
        if views["rear"] is None:
            raise FileNotFoundError(f"cannot read rear reference: {rear}")
    crops = Path(crops) if crops else Path(out).with_suffix("")
    rep = dict(source=str(path), kind=lay or "photo", views={}, warnings=[])
    for k, v in views.items():
        c = chin if k == "front" else None
        if k == "rear" and c is None and "front" in rep["views"] and not rep["views"]["front"]["head_cut"]:
            f = rep["views"]["front"]  # a back view has no face: same person, same camera, so the chin sits at the same share of the figure
            m, _ = reference_mask(v)
            top, low = np.where(m.any(1))[0][[0, -1]]
            fm, _ = reference_mask(views["front"])
            ft = np.where(fm.any(1))[0][0]
            c = top + (f["chin_px"] - ft) / (f["sole_px"] - ft) * (low - top) if top > .012 * v.shape[0] else None
        r = measure_figure(v, c)
        y0 = int(max(0, r["chin_px"]))
        name = f"{crops}_{k}.png"
        cv2.imwrite(name, v[y0:])  # neck-down, one figure only
        r["crop"], r["crop_axis_px"], r["crop_high_px"] = name, r["axis_px"], round(r["sole_px"] - y0, 1)
        rep["views"][k] = r
        rep["warnings"] += [f"{k}: {w}" for w in r["warnings"]]
    if face is not None:
        rep["face"] = f"{crops}_face.png"
        cv2.imwrite(rep["face"], face)
    wh = max(v["outline_wh"] for v in rep["views"].values())
    rep["outline_wh"] = wh
    rep["fits_16x9"] = {k: bool(wh * .965 * H0 <= w * .94) for k, w in (("5view", 536), ("5view-rear", 536), ("3view", 707))}
    Path(out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return {k: v for k, v in rep.items() if k != "views"} | {"views": {k: {a: b for a, b in v.items() if a != "shapes"} for k, v in rep["views"].items()}}
