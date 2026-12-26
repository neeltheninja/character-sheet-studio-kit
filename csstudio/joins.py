"""Find where a returned sheet really put its panel edges.

Body panels are set to each person, and image engines place every edge a few percent off the guide anyway. Measuring the
edges once per anchor keeps every later crop, alignment and proof on the true panels instead of slicing a neighbour."""
import numpy as np
from .layouts import H0, JOIN_KEYS, scale_layout, to_lab

FOUND = 0.58  # share of the edge's length that must show the tone step


def _edge(lab, lo, hi, step=.5, first=False):
    """Best straight edge between columns lo and hi, along the rows of lab: (first column after the edge, share of rows showing it)."""
    k, off = 4, max(0, lo - 6)
    s = lab[:, off:hi + 6]
    b = max(4, s.shape[0] // 60)
    n = s.shape[0] // b
    s = s[:n * b].reshape(n, b, s.shape[1], 3).mean(1)
    c = np.cumsum(np.pad(s, ((0, 0), (1, 0), (0, 0))), 1)
    x = np.arange(k, s.shape[1] - k)
    d = np.linalg.norm((c[:, x + k] - c[:, x]) - (c[:, x] - c[:, x - k]), axis=2) / k
    far = np.pad(d, ((0, 0), (10, 10)), mode="edge")
    d = d - (far[:, :-20] + far[:, 20:]) / 2  # a real panel edge stands out from its surroundings; hair and cloth texture does not
    share = (d > step).mean(0)
    i = int(np.argmax(share + 1e-3 * np.minimum(d, 20).mean(0)))
    if first and (share >= FOUND).any():  # several true edges in reach: the body panels end at the first one
        j = int(np.argmax(share >= FOUND))
        i = j + int(np.argmax(share[j:j + 14]))
    near = np.arange(max(1, x[i] - 5), min(s.shape[1], x[i] + 6))
    sharp = np.linalg.norm(s[:, near] - s[:, near - 1], axis=2).mean(0)
    return off + int(near[int(np.argmax(sharp))]), float(share[i])


def measure_joins(im_bgr, layout, plan=None, reach=.075):
    """plan: fit.json of the guide, for its joins and sheet width; without it the standard positions for this sheet shape are the starting point.
    joins: panel edges in this image's pixels; found: which were measured (the others keep the planned position);
    offsets_px: distance from the plan; corridor_px: clear wall between the front and rear figures."""
    H, W = im_bgr.shape[:2]
    start = scale_layout(layout, W, H, {k: v * (H / H0 if k == "right_split_y" else W / plan["sheet"][0]) for k, v in plan["joins"].items()} if plan else None)
    lab, joins, found = to_lab(im_bgr), {}, {}

    def look(name, area, at, reach_px, wide=None):
        x, share = _edge(area, max(8, at - reach_px), min(area.shape[1] - 8, at + reach_px))
        if wide and (share < FOUND or plan is None and share < .85):  # nothing certain near the expected place: look over everywhere this edge can be, and take the clearly better one
            x2, share2 = _edge(area, int(wide[0]), int(wide[1]), first=name == "body_join_x")
            if share < FOUND or share2 > share + .12:
                x, share = x2, share2
        found[name] = share >= FOUND
        joins[name] = int(x) if found[name] else int(at)
    look("body_join_x", lab, start["body_join_x"], int(reach * W), (.345 * W, .73 * W if start["right_join_x"] is None else .69 * W))
    if not found["body_join_x"]:  # same wall tone on both sides: at the very bottom the close-up's clothing still begins at a straight edge
        at = start["body_join_x"]
        x, share = _edge(lab[int(.972 * H):], at - int(reach * W), at + int(reach * W), step=3)
        if share >= .8:
            joins["body_join_x"], found["body_join_x"] = int(x), True
    if start["right_join_x"] is not None:
        look("right_join_x", lab, start["right_join_x"], int(reach * W), (max(.70 * W, joins["body_join_x"] + .12 * W), .90 * W))
        look("right_split_y", lab[:, joins["right_join_x"] + 6:W - 6].transpose(1, 0, 2), start["right_split_y"], int(.05 * H))
    # front/rear: the middle of the clear wall between the two figures, or the tone line if the engine left one there
    bx = joins["body_join_x"]
    mid = bx // 2
    e = max(6, mid // 50)

    def corridor(rows):
        clear = np.zeros(bx, bool)
        for x0, x1 in ((0, mid), (mid, bx)):
            q = lab[:int(rows * H), x0:x1]
            wall = np.median(np.concatenate([q[:, 3:3 + e], q[:, -3 - e:-3]], 1), 1, keepdims=True)
            clear[x0:x1] = (np.linalg.norm(q - wall, axis=2) > 13).mean(0) < .004
        clear[max(0, mid - 4):mid + 4] |= clear[max(0, mid - 5)] and clear[min(bx - 1, mid + 4)]
        runs, first = [], None
        for x in range(int(.3 * bx), int(.7 * bx) + 1):
            if clear[x] and first is None:
                first = x
            if first is not None and (not clear[x] or x == int(.7 * bx)):
                runs.append((first, x)); first = None
        return max(runs, key=lambda v: v[1] - v[0]) if runs else (mid, mid)
    a, b = corridor(.985)
    if b - a < .006 * bx:  # a soft floor shadow can run between the feet: read the wall above it
        a, b = corridor(.86)
    found["bisector_x"], joins["bisector_x"] = b - a >= .006 * bx, mid
    if found["bisector_x"]:
        x, share = _edge(lab, a - bx // 20, b + bx // 20)
        joins["bisector_x"] = int(x) if share >= FOUND and a - 2 <= x <= b + 2 else (a + b) // 2
    joins = {k: joins[k] for k in JOIN_KEYS if k in joins}
    return {"joins": joins, "found": {k: bool(found[k]) for k in joins}, "offsets_px": {k: int(joins[k] - start[k]) for k in joins},
            "corridor_px": [int(a), int(b)]}
