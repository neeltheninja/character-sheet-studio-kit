"""Face suite: needs one or more finished character sheets (front face in the centre panel). Usage: test_faces.py <layout>:<sheet.png> ..."""
import json, sys, tempfile
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csstudio.baseline import measure_baseline
from csstudio.composite import run_pixel_lock
from csstudio.faces import face_count, face_points, face_stretch
from csstudio.facefix import fix_face_width
from csstudio.figure import measure_reference
from csstudio.fit import build_fit_guide, check_fit
from csstudio.joins import measure_joins
from csstudio.layouts import scale_layout

td, n = Path(tempfile.mkdtemp(prefix="csstudio_faces_")), 0
worst = dict(read=0.0, fixed=0.0, seeded=0.0)
for arg in sys.argv[1:]:
    layout, path = arg.split(":", 1)
    im = cv2.imread(path)
    H, W = im.shape[:2]
    P = scale_layout(layout, W, H, measure_joins(im, layout)["joins"])["portraits"]
    for k, (x0, y0, x1, y1) in P.items():
        assert face_count(im[y0:y1, x0:x1], .25) == (0 if k == "rear_head" else 1), (path, k, "faces")
    x0, y0, x1, y1 = P["center"]
    q, w = im[y0:y1, x0:x1], x1 - x0
    cv2.imwrite(str(td / "ref.png"), q)
    for f in (.88, .93, .97, 1.04, 1.08, 1.14):  # a known stretch must be read, and taken back
        z = cv2.resize(q, None, fx=f, fy=1, interpolation=cv2.INTER_CUBIC)
        d = z.shape[1] - w
        z = z[:, d // 2:d // 2 + w] if d >= 0 else cv2.copyMakeBorder(z, 0, 0, -d // 2, -d - (-d // 2), cv2.BORDER_REPLICATE)
        s = im.copy()
        s[y0:y1, x0:x1] = z
        cv2.imwrite(str(td / "s.png"), s)
        r = fix_face_width(td / "s.png", td / "f.png", identity=td / "ref.png", layout=layout)
        worst["read"] = max(worst["read"], abs(r["before"]["stretch"] / f - 1))
        worst["fixed"] = max(worst["fixed"], abs(r["after"]["stretch"] - 1))
        a = cv2.imread(str(td / "f.png"))
        assert (a[:, :x0] == s[:, :x0]).all() and (a[:, x1:] == s[:, x1:]).all(), "only the centre panel may change"
    rep = measure_reference(path, td / "m.json", crops=td / "m")
    assert rep["kind"] == layout, (path, rep["kind"])
    for size in (1, .3):  # a large and a small face photo
        cv2.imwrite(str(td / "face.png"), cv2.resize(cv2.imread(rep["face"]), None, fx=size, fy=size, interpolation=cv2.INTER_AREA))
        g = build_fit_guide(None, td / "g.png", td / "g.json", layout, body_ref=td / "m.json", face=td / "face.png", height=1590)
        c = g["panels"]["center"]
        v = face_stretch(q, cv2.imread(str(td / "g.png"))[:, c[0]:c[2]])
        assert v["status"] == "measured", v
        worst["seeded"] = max(worst["seeded"], abs(v["stretch"] - 1))
    fit = json.loads((td / "g.json").read_text())
    sq = cv2.imread(str(td / "s.png"))
    r = check_fit(td / "s.png", td / "g.json")
    assert any("wider than the reference" in t for t in r["fails"]), (path, r)
    n += 1
    print(f"[PASS] {Path(path).name}: {rep['kind']}, outline {rep['outline_wh']}, guide {g['aspect']}, 14% wide face rejected", flush=True)
assert worst["read"] < .012 and worst["fixed"] < .012 and worst["seeded"] < .012, worst
print(f"largest errors: stretch read {worst['read']:.2%}, after face-fix {worst['fixed']:.2%}, face placed in a guide {worst['seeded']:.2%}")
print(f"ALL FACE TESTS PASSED ON {n} SHEETS")
