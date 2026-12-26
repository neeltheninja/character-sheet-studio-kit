"""Face detection and face proportion.

Detector: YuNet (OpenCV Zoo, MIT licence, 232 KB, bundled), so glasses, beards, children and turned heads are found; Haar cascades are only the fallback.
Proportion: the generated face is registered onto the reference face and the horizontal/vertical scale of that registration is read. Ratios of eye and
mouth points move by 5% and more with image size alone; the registration reads a known stretch to within half a percent."""
import base64
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / "assets" / "face_detection_yunet_2023mar.onnx"
TURNED = .16          # nose tip this far (in eye distances) off the middle of the eyes: not a straight-on face
SURE = .70            # registration correlation from which the stretch can be trusted; another person's face gives .4-.6
FACE_REVIEW, FACE_FAIL = .035, .06


@lru_cache(None)
def _detector():
    if not MODEL.exists() or not hasattr(cv2, "FaceDetectorYN"):
        return None
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        cv2.setLogLevel(2)
    except Exception:
        pass
    return cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), .5, .3, 200)


def _run(im, thr):
    d = _detector()
    if d is None or min(im.shape[:2]) < 16:
        return []
    d.setInputSize((im.shape[1], im.shape[0]))
    d.setScoreThreshold(float(thr))
    f = d.detect(im)[1]
    return [] if f is None else list(f)


def find_faces(im, thr=.6, side=480):
    """[(x, y, w, h, score)] in image pixels, largest first."""
    s = side / max(im.shape[:2])
    q = cv2.copyMakeBorder(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR), 40, 40, 40, 40, cv2.BORDER_REPLICATE)
    out = [((r[0] - 40) / s, (r[1] - 40) / s, r[2] / s, r[3] / s, float(r[14])) for r in _run(q, thr)]
    return sorted(out, key=lambda r: -r[2] * r[3])


def face_points(im, thr=.6, strict=False, sizes=(64, 80, 96, 112, 128, 144, 160, 184, 208)):
    """Main face: eyes, nose tip and mouth corners (screen left first), as the median over many sizes, plain and mirrored. None without a face.
    strict: for panels that may show the back of a head; a real face is certain at every size."""
    if strict and face_count(im, .15) == 0:
        return None
    found = [f for side in (360, 640) for f in find_faces(im, thr, side)[:1]]
    if not found:
        return None
    x, y, w, h, score = max(found, key=lambda f: f[4])
    pad = .9 * w
    x0, y0 = int(max(0, x - pad)), int(max(0, y - pad))
    crop = im[y0:int(min(im.shape[0], y + h + pad)), x0:int(min(im.shape[1], x + w + pad))]
    pts = []
    for t in sizes:
        s = t / w
        q = cv2.copyMakeBorder(cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), 40, 40, 40, 40, cv2.BORDER_REPLICATE)
        for mirrored in (False, True):
            z = np.ascontiguousarray(q[:, ::-1]) if mirrored else q
            r = _run(z, .5)
            if not r:
                continue
            p = max(r, key=lambda v: v[2] * v[3])[4:14].reshape(5, 2).copy()
            if mirrored:
                p[:, 0] = z.shape[1] - 1 - p[:, 0]
                p = p[[1, 0, 2, 4, 3]]
            pts.append((p - 40) / s)
    if not pts:
        return None
    p = np.median(np.array(pts), 0) + [x0, y0]
    eyes, mouth = (p[0] + p[1]) / 2, (p[3] + p[4]) / 2
    ipd, em = float(np.hypot(*(p[1] - p[0]))), float(np.hypot(*(mouth - eyes)))
    axis = (p[1] - p[0]) / max(ipd, 1e-6)
    return dict(points=p, box=(x, y, w, h), score=score, ipd=ipd, eye_mouth=em, size=float(np.sqrt(ipd * em)), turn=float(np.dot(p[2] - eyes, axis) / max(ipd, 1e-6)),
                tilt_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))), chin_y=float(mouth[1] + .66 * (mouth[1] - eyes[1])))


def face_count(im, min_frac, thr=.80):
    """Faces at least min_frac of the panel's short side wide, or None when the detector is missing. Counted only when seen at two sizes:
    a real face scores .94 and up at both, the back of a head at most .80 at one."""
    if _detector() is None:
        return None
    least = min_frac * min(im.shape[:2])
    return min(sum(f[2] >= least for f in find_faces(im, thr, side)) for side in (320, 560))


def _relief(z):
    g = cv2.createCLAHE(3, (6, 6)).apply(cv2.cvtColor(z, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 2.2)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def face_stretch(ref, im, n=320):
    """Width of the face in `im` relative to the same face in `ref` at equal height: 1.10 is 10% too wide, .90 is 10% too thin."""
    a, b = face_points(ref), face_points(im)
    if a is None or b is None:
        return dict(status="no face in the " + ("reference" if a is None else "sheet"), stretch=None, confidence=0.0)
    if max(abs(a["turn"]), abs(b["turn"])) > TURNED:
        return dict(status=("reference" if abs(a["turn"]) > TURNED else "sheet") + " face is not straight-on", stretch=None, confidence=0.0)
    pa, pb = a["points"], b["points"]
    c, s = pa[[0, 1, 3, 4]].mean(0), n * .34 / a["ipd"]
    A = np.float32([[s, 0, n / 2 - s * c[0]], [0, s, n / 2 - s * c[1]]])
    sim = cv2.estimateAffinePartial2D(np.float32(pb), np.float32(pa))[0]
    if sim is None:
        return dict(status="faces do not register", stretch=None, confidence=0.0)
    B = (np.vstack([A, [0, 0, 1]]) @ np.vstack([sim, [0, 0, 1]]))[:2].astype(np.float32)
    fa, fb = (_relief(cv2.warpAffine(z, M, (n, n), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)) for z, M in ((ref, A), (im, B)))
    yy, xx = np.mgrid[0:n, 0:n]
    mask = ((((xx - n / 2) / (n * .34)) ** 2 + ((yy - n / 2) / (n * .33)) ** 2) < 1).astype(np.uint8) * 255
    W, cc = np.eye(2, 3, dtype=np.float32), 0.0
    try:
        for sig in (9, 5, 1):
            cc, W = cv2.findTransformECC(cv2.GaussianBlur(fa, (0, 0), sig), cv2.GaussianBlur(fb, (0, 0), sig), W, cv2.MOTION_AFFINE, (3, 120, 1e-6), mask, 5)
    except cv2.error:
        return dict(status="faces do not register", stretch=None, confidence=0.0)
    v = float(np.hypot(W[0, 0], W[1, 0]) / max(1e-6, np.hypot(W[0, 1], W[1, 1])))
    return dict(status="measured" if cc >= SURE else "unsure: the two faces do not match closely", stretch=round(v, 4), confidence=round(float(cc), 3))


def pack_face(im, width=420):
    """The face with some room around it as a small JPEG string, so a fit report can carry its own identity reference."""
    f = face_points(im)
    if f is None:
        return None
    x, y, w, h = f["box"]
    q = im[int(max(0, y - .5 * h)):int(min(im.shape[0], y + 1.4 * h)), int(max(0, x - .5 * w)):int(min(im.shape[1], x + 1.5 * w))]
    s = min(1.0, width / q.shape[1])
    return base64.b64encode(cv2.imencode(".jpg", cv2.resize(q, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()


def unpack_face(s):
    return cv2.imdecode(np.frombuffer(base64.b64decode(s), np.uint8), cv2.IMREAD_COLOR)
