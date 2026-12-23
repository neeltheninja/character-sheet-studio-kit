"""Body-fit suite: every body, garment, prop and headpiece in all three layouts, and the sheets that must be rejected. No photos needed."""
import json, sys, tempfile
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from csstudio.align import align_body_figure_silhouette
from csstudio.baseline import measure_baseline
from csstudio.composite import run_pixel_lock
from csstudio.fit import PRESETS, build_fit_guide, check_fit
from csstudio.layouts import FACES, LAYOUTS, W0, WIDE, scale_layout
from csstudio.sheet_gate import OPEN, validate

td = Path(tempfile.mkdtemp(prefix="csstudio_fit_"))
H = 1590
n = 0


def ok(msg):
    global n
    n += 1
    print(f"[PASS {n}] {msg}")


def flat_sheet(fit, warp=None, tones=(150, 95, 170), name="flat.png"):
    """A flat stand-in for a photo: the guide's body silhouettes in colour on a grey wall, one flat tone per close-up."""
    m = cv2.imread(str(td / "m.png"), 0)
    im = np.full((*m.shape, 3), 128, np.uint8)
    for k in ("front", "rear"):
        x0, _, x1, _ = fit["panels"][k]
        half = m[:, x0:x1] if warp is None else warp(m[:, x0:x1])
        im[:, x0:x1][half > 127] = (60, 80, 110)
    for tone, k in zip(tones, [k for k in fit["panels"] if k not in ("front", "rear")]):
        x0, y0, x1, y1 = fit["panels"][k]
        im[y0:y1, x0:x1] = (tone, tone + 6, tone + 12)
    cv2.imwrite(str(td / name), im)
    return td / name


def guide(**kw):
    return build_fit_guide(out_path=td / "g.png", report_path=td / "fit.json", mask_out=td / "m.png", height=H, **kw)


C = {
    "long coat": dict(preset="adult_average", garment={"top": "shoulder", "hem": .93, "half": .21}),
    "full-length veil": dict(preset="adult_average", garment={"top": "crown", "hem": .98, "half": .25}),
    "child in a cloak": dict(preset="child_7_9", garment={"top": "shoulder", "hem": .95, "half": .26}),
    "staff taller than the head": dict(preset="adult_average", prop={"side": "viewer_left", "top": 1.12}),
    "dwarfism with a walking stick": dict(preset="adult_dwarfism", prop={"side": "viewer_right", "top": .52, "half": .02}),
    "broad with a shield": dict(preset="adult_broad", prop={"side": "viewer_left", "top": .72, "bottom": .28, "half": .13}),
    "plus-size, coat, turban, staff": dict(preset="adult_plus", garment={"top": "shoulder", "hem": .90, "half": .235}, prop={"side": "viewer_left", "top": 1.12, "half": .018}, headwear={"rise": .22, "half": .46}),
    "lean adult in a tall hat": dict(preset="adult_lean", headwear={"rise": .8, "half": .6}),
}
CASES = {(k, lay): dict(preset=k, layout=lay) for lay in LAYOUTS for k in PRESETS} | {(k, lay): dict(layout=lay, **kw) for k, kw in C.items() for lay in ("5view", "5view-rear")}
fits = {}
for (name, lay), kw in CASES.items():
    f = fits[name, lay] = guide(**kw)
    p, official = f["panels"], LAYOUTS[lay]
    assert f["layout"] == lay and set(p) == set(official["body_halves"]) | set(official["portraits"]), "a layout must keep all its panels"
    assert f["sheet"][0] in (W0, WIDE) and f["faces_vs_official"] >= 1 and p["center"][2] - p["center"][0] >= official["portraits"]["center"][2] - official["portraits"]["center"][0] - 1, "faces must never be narrowed"
    m = cv2.imread(str(td / "m.png"), 0)
    for k in ("front", "rear"):
        q = m[:, p[k][0]:p[k][2]] > 127
        ys, xs = np.where(q)
        assert ys.min() == 0 and abs(ys.max() / H - f["sole_frac"]) < .012, (name, lay, "the body must run from the top edge to the floor line")
        assert xs.min() > 8 and q.shape[1] - xs.max() > 8 and (xs.max() - xs.min()) / q.shape[1] > (.60 if lay == "3view" else .70), (name, lay, "the body must cover its panel without being cut")
    r = check_fit(flat_sheet(f), td / "fit.json")
    left = [x for x in r["review"] if "no clear face" not in x]  # flat tones have no faces
    assert not r["fails"] and not left, (name, lay, r)
for lay in LAYOUTS:
    ok(f"{lay}: " + ", ".join(f"{k} {f['aspect']}" for (k, l), f in fits.items() if l == lay))
assert all(fits[k, l]["sheet"][0] == W0 for k in ("adult_lean", "adult_average", "youth_10_12") for l in LAYOUTS), "ordinary bodies keep the official 16:9 sheet"
assert all(fits[k, "5view-rear"]["sheet"][0] == WIDE for k in ("toddler_2_3", "child_7_9", "adult_broad", "adult_plus", "adult_dwarfism"))
ok("ordinary bodies stay 16:9; children, dwarfism, broad and plus-size go 21:9 with full-size faces")

assert guide(preset="adult_average", layout="5view-rear", garment={"top": "waist", "hem": .99, "half": .33})["verdict"] == "ASK"
ok("a ball gown that cannot fit is reported with ASK")

f = guide(preset="adult_dwarfism", layout="5view-rear")
w = f["body_panel_px"]
pad = lambda m, l, r, t=0: cv2.copyMakeBorder(m, t, 0, l, r, cv2.BORDER_CONSTANT)
BAD = {
    "body slimmed 20%": lambda m: pad(cv2.resize(m, (int(w * .8), H)), (w - int(w * .8)) // 2, w - int(w * .8) - (w - int(w * .8)) // 2),
    "head to toe instead of cut at the chin": lambda m: pad(cv2.resize(m, (w, int(H * .84))), 0, 0, H - int(H * .84)),
    "body stops short of the bottom": lambda m: np.vstack([cv2.resize(m, (w, int(H * .84))), np.zeros((H - int(H * .84), w), np.uint8)]),
    "arm cut by the panel edge": lambda m: np.roll(m, int(w * .09), 1) * (np.arange(w) >= int(w * .09)).astype(np.uint8),
}
for name, fn in BAD.items():
    r = check_fit(flat_sheet(f, fn), td / "fit.json")
    assert r["verdict"] == "FAIL", (name, r)
    ok(f"rejected: {name} ({r['fails'][0]})")
im = cv2.imread(str(flat_sheet(f)))
x = f["panels"]["center"][0]
thin = cv2.resize(im[:, x:], (int((im.shape[1] - x) * .60), H))  # the same faces squeezed into 60% of their width
cv2.imwrite(str(td / "thin.png"), np.hstack([cv2.resize(im[:, :x], (im.shape[1] - thin.shape[1], H)), thin]))
r = check_fit(td / "thin.png", td / "fit.json")
assert any("face panels" in v for v in r["fails"]), r
ok("rejected: narrowed faces")

for k in LAYOUTS:
    for a, b in ((2828, 1590), (2752, 1536), (3840, 2160), (5440, 3060), (3710, 1590), (4096, 1754), (6122, 2624)):
        g = scale_layout(k, a, b)
        assert g["regions"]["rear"][2] == g["portraits"]["center"][0] and g["regions"]["front"][2] == g["regions"]["rear"][0]
        assert abs((a - g["body_join_x"]) / b * 1590 - FACES[k]) < .01 * FACES[k] + 4, (k, a, b)
assert scale_layout("5view-rear", 2828, 1590)["portraits"]["rear_head"] == (2252, 786, 2828, 1590)
ok("official 16:9 geometry unchanged; face block keeps its official size on 21:9")

for (wave, canvas), text in OPEN.items():
    t = {"status": "ready", "prompt": text, "dispatch": {"wave": wave, "calls": 1, "n_iterations": 1, "target": "whole_sheet", "canvas": canvas, "reference": "t", "save_to": "r/takes/1/raw"}} | ({"parent": "t"} if wave == "B" else {})
    s = {"assembly": "native_full_sheet", "layout": "5view-rear", "geometry_id": "f8-neck-rear-v1", "template_url": "t"}
    assert validate(s, {"prompt": text, "takes": {"1": t}}, "1") == 1
    t["dispatch"]["canvas"] = "21:9" if canvas == "16:9" else "16:9"
    try:
        validate(s, {"prompt": text, "takes": {"1": t}}, "1")
        raise SystemExit("a prompt for the other sheet shape was accepted")
    except ValueError:
        pass
ok("one-sheet gate for 16:9 and 21:9")

rng = np.random.default_rng(1)
im = cv2.imread(str(flat_sheet(f)))
im = np.clip(im + rng.normal(0, 1.2, im.shape), 0, 255).astype(np.uint8)
cv2.imwrite(str(td / "a.png"), im)
b = measure_baseline(td / "a.png", "5view-rear", td / "b.json", td / "fit.json")
assert all(abs(b["joins"][k] - f["joins"][k]) <= 3 for k in f["joins"]), (b["joins"], f["joins"])
ed = im.copy()
x0, _, x1, _ = f["panels"]["front"]
shirt = np.zeros(im.shape[:2], bool)
shirt[200:700, x0:x1] = (im[200:700, x0:x1, 2] < 118) & (im[200:700, x0:x1, 0] < 80)
ed[shirt] = (40, 40, 150)
cv2.imwrite(str(td / "r.png"), ed)
q = run_pixel_lock(td / "a.png", td / "r.png", td / "o.png", td / "d.png", td / "q.json", "5view-rear", baseline=td / "b.json")
z = q["zero_change_proof"]
out = cv2.imread(str(td / "o.png"))
assert z["outside_max_diff"] == 0 and z["unedited_bit_exact_pct"] == 100 and out.shape == im.shape
assert (out[:, f["panels"]["center"][0]:] == im[:, f["panels"]["center"][0]:]).all() and (out[shirt][:, 2] > 120).mean() > .95
ok("pixel lock on a 21:9 five-panel sheet: shirt changed, every other pixel identical")

body = im[:, x0:x1]
h, w = body.shape[:2]
figure = np.abs(body.astype(int) - 128).max(2) > 9
yy, xx = np.mgrid[0:h, 0:w]
shadow = 1 - .45 * np.exp(-(((yy - .985 * h) / (.018 * h)) ** 2)) * (np.abs(xx - w / 2) < .33 * w) * ~figure
edited = body.astype(np.float32)
edited[figure & (yy < .5 * h)] = (120, 60, 50)
edited *= shadow[:, :, None]
for scale, dx, dy in ((1, 0, 0), (1.006, -3, 0), (.985, 6, 4), (1.02, -12, -5)):
    known = np.float32([[scale, 0, dx], [0, scale, dy], [0, 0, 1]])
    moved = np.clip(cv2.warpAffine(edited, known[:2], (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) + rng.normal(0, 1.2, body.shape), 0, 255).astype(np.uint8)
    _, i = align_body_figure_silhouette(moved, body)
    back = np.float32([[i.get("scale", 1), 0, i.get("tx", 0)], [0, i.get("scale", 1), i.get("ty", 0)], [0, 0, 1]])
    pts = np.float32([[.2 * w, .05 * h, 1], [.8 * w, .05 * h, 1], [.1 * w, .5 * h, 1], [.9 * w, .5 * h, 1], [.5 * w, .96 * h, 1]]).T
    assert np.abs(back @ known @ pts - pts).max() < 1.2, (scale, dx, dy, i)
    assert scale != 1 or i["method"] == "identity", i
ok("a displaced body goes back onto the parent; one that already matches is not moved by a contact shadow")

x0, y0, x1, y1 = f["panels"]["rear_head"]
h, w = y1 - y0, x1 - x0
top = int(.72 * h)
a, r = im.copy(), im.copy()
cloth = np.s_[y0 + top:y1, x0:x1]
a[cloth] = np.clip(np.float32((60, 80, 110)) + rng.normal(0, 1.2, a[cloth].shape), 0, 255)
r[cloth] = np.clip(np.float32((130, 70, 40)) + rng.normal(0, 1.2, r[cloth].shape), 0, 255)
cv2.imwrite(str(td / "wa.png"), a)
cv2.imwrite(str(td / "wr.png"), r)
for gap in (4, 0):
    x, y = w - 1 - gap, h - 1 - gap
    (td / f"w{gap}.rear.json").write_text(json.dumps({"geometry_id": "f8-neck-rear-v1", "panels": {"rear_head": {"allow": {"cloth": f"{gap},{top - 10} {x},{top - 10} {x},{y} {gap},{y}"}}}}))
    q = run_pixel_lock(td / "wa.png", td / "wr.png", td / "wo.png", td / "wd.png", td / f"w{gap}.json", "5view-rear", baseline=td / "b.json")
    left = q["locks"]["rear_head"]["left_behind"]
    assert bool(left) == bool(gap) and q["locks"]["rear_head"]["ok"] == (not gap) and (not gap or q["verdict"] != "PASS"), (gap, q["locks"], q["verdict"])
out = cv2.imread(str(td / "wo.png"))
assert (out[cloth][..., 0] > 110).all(), "old cloth left at the panel edge"
ok("a window that stops short of the panel edge is reported; one that reaches it leaves no old cloth")
print(f"ALL {n} BODY-FIT TESTS PASSED")
