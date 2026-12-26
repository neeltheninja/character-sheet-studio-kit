"""Free rescue for one defect: a frontal close-up that came back a little too wide or too thin. Only that panel is resampled, only sideways."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from .faces import face_points, face_stretch, unpack_face
from .joins import measure_joins
from .layouts import scale_layout

LIMIT = .16  # beyond this the head itself was redrawn, not just stretched


def fix_face_width(sheet_path, out_path, fit_path=None, identity=None, layout=None, report_path=None):
    fit = json.loads(Path(fit_path).read_text(encoding="utf-8")) if fit_path else None
    im = cv2.imread(str(sheet_path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"cannot read sheet: {sheet_path}")
    ref = cv2.imread(str(identity), cv2.IMREAD_COLOR) if identity else unpack_face(fit["identity_ref"]) if fit and fit.get("identity_ref") else None
    if ref is None:
        raise ValueError("face-fix needs --identity, or a fit.json whose guide was built with --face")
    layout = layout or (fit["layout"] if fit else "5view")
    H, W = im.shape[:2]
    x0, y0, x1, y1 = scale_layout(layout, W, H, measure_joins(im, layout, fit)["joins"])["portraits"]["center"]
    q, w = im[y0:y1, x0:x1], x1 - x0
    before = face_stretch(ref, q)
    res = dict(before=before, panel=[x0, y0, x1, y1], changed=False)
    r = before["stretch"]
    if before["status"] != "measured":
        res["result"] = "not corrected: " + before["status"]
    elif abs(r - 1) < .012:
        res["result"] = "already at natural width"
    elif abs(r - 1) > LIMIT:
        res["result"] = f"not corrected: {r - 1:+.0%} is more than this can repair; the sheet needs a new take"
    else:
        p = face_points(q)
        axis = float((p["points"][0][0] + p["points"][1][0]) / 2)
        # the head (ears and hair included) gets one uniform scale; the wall and shoulders beside it take up the difference
        head = min(1.75 * p["ipd"] / r, .86 * min(axis, w - axis) / max(1.0, r))
        d = [-axis, -head, 0, head, w - 1 - axis]
        s = [-axis, -head * r, 0, head * r, w - 1 - axis]
        inner = np.linspace(-head, head, 9)
        xs = np.r_[d[0], inner, d[-1]]
        ys = np.r_[s[0], inner * r, s[-1]]
        src = PchipInterpolator(xs, ys)(np.arange(w) - axis) + axis
        mx = np.repeat(src[None].astype(np.float32), y1 - y0, 0)
        my = np.repeat(np.arange(y1 - y0, dtype=np.float32)[:, None], w, 1)
        out = im.copy()
        out[y0:y1, x0:x1] = cv2.remap(q, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        after = face_stretch(ref, out[y0:y1, x0:x1])
        res.update(after=after, changed=True, result="corrected" if after["stretch"] and abs(after["stretch"] - 1) <= .02 else "check: not fully corrected")
        cv2.imwrite(str(out_path), out)
    if report_path:
        Path(report_path).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
