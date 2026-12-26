"""Free repair of the faint tone line engines often leave on the wall between the front and the back body.

No mask, so no patches: both body panels get a slow tone ramp that is strongest at the line and gone at their far edges, just enough for the two
sides to meet halfway. Shapes, edges and texture are untouched; only the two body panels change."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from .joins import measure_joins
from .layouts import from_lab, scale_layout, to_lab


def wall_line(im, layout, fit=None):
    """(column of the strongest line, Lab difference left minus right for every row, rows that can be read, body join).
    A line is looked for in two places: anywhere in the clear strip of wall between the figures, and a little beyond it but only by the rows below
    the hands. A sleeve or hand edge never passes both: it is outside the strip, and it ends where the arm ends."""
    H, W = im.shape[:2]
    j = measure_joins(im, layout, fit)
    bx, (a, b) = j["joins"]["body_join_x"], j["corridor_px"]
    lab, u = to_lab(im[:, :bx]), max(1, round(H / 800))
    near, far, k, low = 2 * u, 10 * u, 4 * u, slice(int(.62 * H), int(.92 * H))
    cum = np.cumsum(np.pad(lab, ((0, 0), (1, 0), (0, 0))), 1)

    def read(rows, lo, hi, left, right):
        x = np.arange(int(lo), int(hi))
        c = cum[rows]
        step = np.median((c[:, x + k] - c[:, x]) / k - (c[:, x] - c[:, x - k]) / k, 0)  # one value per column: a line runs down the wall
        at = int(x[np.argmax(np.linalg.norm(step, axis=1))])
        L, R = lab[:, max(left, at - far):at - near], lab[:, at + near:min(right, at + far)]
        d = np.median(L, 1) - np.median(R, 1)
        calm = np.maximum(np.abs(L - np.median(L, 1, keepdims=True)).mean((1, 2)), np.abs(R - np.median(R, 1, keepdims=True)).mean((1, 2))) < 4.0
        calm &= (np.abs(d[:, 1:]).max(1) < 12) & (np.abs(d[:, 0]) < 30)  # cloth or a hand at the line, not wall
        return at, d, ndi.binary_opening(calm, np.ones(5 * u)), bx
    found = [((a + b) // 2, np.zeros((H, 3), np.float32), np.zeros(H, bool), bx)]
    if j["found"]["bisector_x"] and b - a > 2 * near + 10 * u:
        found.append(read(slice(int(.02 * H), int(.60 * H)), a + near + k, b - near - k, a, b))
    r = read(low, .42 * bx, .58 * bx, 0, bx)
    here = np.zeros(H, bool)
    here[low] = True
    if (r[2] & here).sum() > .6 * here.sum() and line_size(r[1], r[2] & here, H) > 1.0:
        above = np.abs(r[1][:, 0]) < 1.5 * np.percentile(np.abs(r[1][r[2] & here, 0]), 95) + 2  # higher up, a much bigger jump is clothing
        found.append((r[0], r[1], r[2] & (here | above), bx))
    return max(found, key=lambda v: line_size(v[1], v[2], H))


def line_size(d, calm, H):
    """How strong the line is where it is strongest: 85th percentile over the readable rows, grain averaged out."""
    if calm.sum() < 20:
        return 0.0
    w = np.maximum(ndi.gaussian_filter1d(calm.astype(np.float32), H / 160), 1e-3)
    s = np.stack([ndi.gaussian_filter1d(np.where(calm, d[:, i], 0).astype(np.float32), H / 160) / w for i in range(3)], 1)
    return float(np.percentile(np.linalg.norm(s[calm], axis=1), 85))


def _even(im, at, d, calm, bx):
    """One line taken out: a tone ramp on each side that is strongest at the line and gone at the far edge of the body panels."""
    H = im.shape[0]
    s, ok = H / 110, calm.astype(np.float32)
    w = ndi.gaussian_filter1d(ok, s, mode="nearest")
    ramp = np.stack([ndi.gaussian_filter1d(np.where(calm, d[:, i], 0).astype(np.float32), s, mode="nearest") / np.maximum(w, 1e-3) for i in range(3)], 1)
    good = np.where(w > .05)[0]
    for i in range(3):  # rows without clear wall take the nearest readable value
        ramp[:, i] = np.interp(np.arange(H), good, ramp[good, i])
    x = np.arange(bx, dtype=np.float32)
    fall = lambda t: .5 + .5 * np.cos(np.pi * np.clip(t, 0, 1))
    gain = np.where(x < at, -.5 * fall((at - x) / (.92 * at)), .5 * fall((x - at) / (.92 * (bx - at))))
    lab = to_lab(im[:, :bx])
    L = lab[..., 0:1]
    lab += ramp[:, None, :] * gain[None, :, None] * np.clip(L / 30, 0, 1) * np.clip((100 - L) / 12, 0, 1)
    u = max(1, round(H / 800))
    a, b = at - u - 1, at + u + 1  # the line itself is a blend of both sides: bridge it
    t = np.linspace(0, 1, b - a + 1)[None, 1:-1, None]
    bridge = lab[:, a:a + 1] * (1 - t) + lab[:, b:b + 1] * t
    lab[calm, a + 1:b] = bridge[calm]
    out = im.copy()
    out[:, :bx] = from_lab(lab + np.random.default_rng(0).normal(0, .12, lab.shape[:2] + (1,)).astype(np.float32) * [1, 0, 0])
    return out


def fix_wall_line(sheet_path, out_path, layout=None, fit_path=None, report_path=None):
    fit = json.loads(Path(fit_path).read_text(encoding="utf-8")) if fit_path else None
    im = cv2.imread(str(sheet_path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"cannot read sheet: {sheet_path}")
    layout = layout or (fit["layout"] if fit else "5view")
    H, out, res, lines = im.shape[0], im, dict(changed=False), []
    for turn in range(4):
        at, d, calm, bx = wall_line(out, layout, fit)
        size = round(line_size(d, calm, H), 2)
        if turn == 0:
            res.update(line_x=at, step_before=size)
        res["step_after"] = size
        if size < (1.2 if turn == 0 else 1.6) or calm.mean() < .35 or turn == 3:
            break
        lines.append(at)
        out = _even(out, at, d, calm, bx)
    if lines:
        res.update(changed=True, lines_x=lines, result="corrected" if res["step_after"] < 2.0 else "improved, a line is still visible: view it")
        cv2.imwrite(str(out_path), out)
    else:
        res["result"] = "no line worth correcting" if res["step_before"] < 1.2 else "not corrected: too little clear wall between the figures"
    if report_path:
        Path(report_path).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
