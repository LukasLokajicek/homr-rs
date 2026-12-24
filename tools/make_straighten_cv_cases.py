"""Makes crates/homr-cv/tests/data/straighten.npz: what OpenCV 5.1.0 answers to random small inputs, for the functions
that only the straightening of pages needs."""
from pathlib import Path
import cv2, numpy as np

rng = np.random.default_rng(20261224)
out, n = {}, {}

def put(kind, **arrays):
    i = n[kind] = n.get(kind, -1) + 1
    for k, v in arrays.items():
        out[f"{kind}/{i}/{k}"] = np.ascontiguousarray(v)

size = lambda lo, hi: tuple(int(v) for v in rng.integers(lo, hi, 2))
ints = lambda *v: np.array(v, np.int32)

def picture(h, w, channels):
    """Noise, soft areas, or soft areas with little noise, with one channel or three."""
    img = rng.random((h, w, channels)).astype(np.float32)
    s = float(rng.choice([0, 1, 3, 6]))
    if s:
        img = cv2.GaussianBlur(img, (0, 0), s).reshape(h, w, channels)
        img = (img - img.min()) / max(float(np.ptp(img)), 1e-6)
    img = np.clip(img * 255 + rng.normal(0, float(rng.choice([0, 3])), img.shape), 0, 255).astype(np.uint8)
    return img if channels == 3 else img[..., 0]

for i in range(60):
    img = picture(*size(1, 60 if i % 4 else 12), 3 if i % 3 == 0 else 1)
    put("filters", input=img, median7=cv2.medianBlur(img, 7), median21=cv2.medianBlur(img, 21),
        close17=cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))),
        close41=cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))))
for i in range(30):
    img = picture(*size(1, 90), 1)
    put("gauss", input=img, sigma8=cv2.GaussianBlur(img, (0, 0), 8), sigma2=cv2.GaussianBlur(img, (0, 0), 2.3))
for i in range(80):
    img = picture(*size(1, 90), 1)
    low, high = (15, 45) if i % 2 else sorted(int(v) for v in rng.integers(0, 500, 2))
    put("canny", input=img, limits=ints(low, high), output=cv2.Canny(img, low, high))
for i in range(60):
    img = (rng.random(size(1, 50)) < rng.uniform(0.3, 0.8)).astype(np.uint8) * 255
    put("regions", input=img, sides=cv2.connectedComponents(img, connectivity=4)[1].astype(np.int32),
        corners=cv2.connectedComponents(img, connectivity=8)[1].astype(np.int32))
for i in range(300):
    pts = rng.integers(0, int(rng.choice([6, 30, 800])), (int(rng.integers(1, 40)), 2)).astype(np.int32)
    if i % 2:
        pts = cv2.convexHull(pts)
    pts = pts.reshape(-1, 2)
    pts = pts[np.any(pts != np.roll(pts, 1, axis=0), axis=1)]  # OpenCV refuses some outlines with equal neighbours
    if len(pts) == 0:
        continue
    length = cv2.arcLength(pts, True)
    share = float(rng.choice([0, 0.01, 0.03, 0.08, 0.3]))
    try:
        approx = cv2.approxPolyDP(pts, share * length, True)
    except cv2.error:  # the two ends of a part are equal
        continue
    put("approx", input=pts, length=np.array([length]), epsilon=np.array([share * length]),
        output=approx.reshape(-1, 2).astype(np.int32))
for i in range(40):
    h, w = size(4, 70)
    img = picture(h, w, 1)
    tw, th = size(4, 90)
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]]) + rng.uniform(-0.25, 0.25, (4, 2)) * [w, h]
    corners = corners.astype(np.float32)
    target = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    m = cv2.getPerspectiveTransform(corners, target)
    put("warp", input=img, corners=corners.astype(np.float64), matrix=m,
        output=cv2.warpPerspective(img, m, (tw, th), flags=cv2.INTER_CUBIC))
a, b = np.meshgrid(np.arange(256, dtype=np.uint8), np.arange(256, dtype=np.uint8))
put("divide", a=a, b=b, output=cv2.divide(a, b, scale=255))
for i in range(80):
    h, w = size(1, 90)
    img = picture(h, w, 3 if i % 3 else 1)
    th, tw = int(rng.integers(1, h + 1)), int(rng.integers(1, w + 1))
    if i % 4 == 0:  # whole steps
        fy, fx = (2, 2) if i % 8 else size(1, 6)
        img = picture(th * fy, tw * fx, 3 if i % 3 else 1)
    put("area", input=img, output=cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA))

path = Path(__file__).parent.parent / "crates/homr-cv/tests/data/straighten.npz"
np.savez_compressed(path, **out)
print(n, path.stat().st_size)
