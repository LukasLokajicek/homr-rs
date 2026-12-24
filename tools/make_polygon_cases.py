"""Makes crates/homr-cv/tests/data/polygons.npz: what OpenCV answers about rotated rectangles, ellipses and convex
polygons, which homr-cv must answer the same. Needs opencv-python 5.1.0, as homr a48efea installs it.

Usage: python tools/make_polygon_cases.py [seed] [times as many cases] [file]"""
import sys
from pathlib import Path
import cv2, numpy as np

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261223
times = int(sys.argv[2]) if len(sys.argv) > 2 else 1
default = Path(__file__).parent.parent / "crates/homr-cv/tests/data/polygons.npz"
path = Path(sys.argv[3]) if len(sys.argv) > 3 else default
rng = np.random.default_rng(seed)
out = {}

def join(point_lists):
    return (np.array([len(p) for p in point_lists], np.int32),
            np.concatenate([np.asarray(p).reshape(-1, 2) for p in point_lists]).astype(np.int32))

def blobs(h, w):
    img = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), float(rng.choice([0.6, 1.0, 2.0, 4.0])))
    return (img > np.quantile(img, rng.uniform(0.3, 0.9))).astype(np.uint8)

def contours(count):
    """Outlines of random areas, of drawn ellipses, rectangles and lines, and plain random points."""
    found = []
    while len(found) < count:
        kind = rng.integers(4)
        at = int(rng.integers(0, 3000))
        if kind == 0:
            all_of_them = cv2.findContours(blobs(60, 80), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]
            few = [c.reshape(-1, 2) for c in all_of_them[:4]]
        elif kind == 1:
            img = np.zeros((90, 120), np.uint8)
            shape = ((60 + rng.uniform(-3, 3), 45 + rng.uniform(-3, 3)), tuple(rng.uniform(1, 50, 2)), rng.uniform(0,
                180))
            if rng.integers(2): cv2.ellipse(img, shape, 1, -1)
            else: cv2.fillPoly(img, [cv2.boxPoints(shape).astype(np.int32)], 1)
            few = [c.reshape(-1, 2) for c in cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]]
        elif kind == 2:
            n = int(rng.choice([1, 2, 3, 4, 5, 5, 5, 6, 7, 12, 30]))
            few = [rng.integers(0, int(rng.choice([2, 3, 5, 10, 60])), (n, 2))]
        else:
            step = rng.integers(-4, 5, 2)
            few = [np.arange(int(rng.integers(1, 9)))[:, None] * step]
        found += [c + (at, at // 2) for c in few]
    return [c.astype(np.int32) for c in found[:count]]

points = contours(1500 * times)
out["contours/lengths"], out["contours/points"] = join(points)
flat = lambda r: [*r[0], *r[1], r[2]]
out["contours/min_area_rect"] = np.array([flat(cv2.minAreaRect(p.reshape(-1, 1, 2))) for p in points], np.float64)
fits = []
for i, p in enumerate(p for p in points if len(p) >= 5):
    cv2.setRNGSeed(i + 1)
    fits.append(flat(cv2.fitEllipse(p.reshape(-1, 1, 2))))
out["contours/fit_ellipse"] = np.array(fits, np.float64)
# Several fits without a new seed: each must leave OpenCV's random numbers where the next one finds them.
cv2.setRNGSeed(77)
out["contours/fit_ellipse_in_a_row"] = np.array(
    [flat(cv2.fitEllipse(p.reshape(-1, 1, 2))) for p in points if len(p) >= 5], np.float64)

def rects(n):
    r = np.concatenate([rng.uniform(-50, 3000, (n, 2)), rng.uniform(0, 300, (n, 2)), rng.uniform(-200, 200, (n, 1))], 1)
    whole = rng.integers(3, size=n) == 0
    r[whole] = np.round(r[whole])
    r[rng.integers(5, size=n) == 0, 4] = 0
    r[rng.integers(9, size=n) == 0, 2] *= 0.01
    return r

as_rect = lambda r: ((r[0], r[1]), (r[2], r[3]), r[4])
boxes = rects(2000 * times)
out["box_points/input"] = boxes
out["box_points/output"] = np.array([cv2.boxPoints(as_rect(r)) for r in boxes], np.float32).reshape(-1, 8)

def ellipse(center, axes, angle, start=0, end=360, delta=1):
    return cv2.ellipse2Poly(center, axes, angle, start, end, delta).reshape(-1, 2)

whole_turn = [[*map(int, rng.integers(-20, 3000, 2)), *map(int, rng.integers(0, 40, 2)), int(rng.integers(-400, 800)),
    0, 360, 1]
              for _ in range(150 * times)]
whole_turn += [[1000, 1000, 40000, 30000, a, 0, 360, 1] for a in (0, 45, 90, 137, 360, -1)]
arcs = [[*map(int, rng.integers(-20, 3000, 2)), *map(int, rng.integers(0, 90, 2)), *map(int, rng.integers(-800, 800,
    3)), int(rng.integers(1, 181))]
        for _ in range(150 * times)]
out["ellipse/input"] = np.array(whole_turn + arcs, np.int32)
out["ellipse/lengths"], out["ellipse/points"] = join(
    [ellipse((a, b), (c, d), e, f, g, h) for a, b, c, d, e, f, g, h in whole_turn + arcs])

def polygon(near):
    kind = rng.integers(5)
    center = tuple(float(near[i] + rng.uniform(-40, 40)) for i in (0, 1))
    size = tuple(float(v) for v in (rng.uniform(5, 90), rng.choice([rng.uniform(0, 6), rng.uniform(0, 60)])))
    angle = float(rng.choice([0, 0, rng.uniform(-5, 5), rng.uniform(-90, 90)]))
    if kind == 0:
        return ellipse(tuple(map(int, center)), tuple(int(v / 4) for v in size), int(angle))
    if kind == 1:
        return cv2.convexHull(rng.integers(0, 40, (12, 2)).astype(np.int32) + np.array(near, np.int32)).reshape(-1, 2)
    if kind == 2:  # whole boxes on a coarse grid share sides and corners
        x, y, w, h = (int(v) * 5 for v in rng.integers(0, 6, 4))
        return np.array([[x, y + h], [x, y], [x + w, y], [x + w, y + h]]) + np.array(near)
    return cv2.boxPoints((center, size, angle)).astype(np.int64)

pairs, area, inside, overlaps = [], [], [], []
for i in range(4000 * times):
    near = [int(v) for v in rng.integers(0, 2500, 2)]
    a, b = polygon(near).astype(np.int64), polygon(near).astype(np.int64)
    if i % 40 == 0: b = a.copy()
    if i % 7 == 0: b = b[::-1]
    pairs += [a, b]
    area.append(cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))[0])
    around = [*a[:3], *a.min(0) + rng.integers(-2, 12, (3, 2))]
    inside.append([*(int(cv2.pointPolygonTest(b, (float(x), float(y)), False)) for x, y in around)])
    pairs.append(np.array(around))
out["pairs/lengths"], out["pairs/points"] = join(pairs)
out["pairs/area"] = np.array(area, np.float32)
out["pairs/point_test"] = np.array(inside, np.int32)

r1 = rects(5000 * times)
r2 = rects(5000 * times)
r2[:, :2] = r1[:, :2] + rng.uniform(-200, 200, (len(r1), 2)) * rng.random((len(r1), 1))
r2[::50] = r1[::50]
r2[1::50] = r1[1::50] + [1, 0, 0, 0, 0]
touching = np.arange(2, len(r1), 25)
r1[touching, 4] = r2[touching, 4] = 0
r1[touching] = np.round(r1[touching])
r2[touching] = r1[touching] + np.stack([r1[touching, 2], *np.zeros((4, len(touching)))], 1)
out["rects/a"], out["rects/b"] = r1, r2
out["rects/intersect"] = np.array(
    [cv2.rotatedRectangleIntersection(as_rect(a), as_rect(b))[0] != cv2.INTERSECT_NONE for a, b in zip(r1, r2)],
        np.uint8)

np.savez_compressed(path, **out)
print({k: v.shape for k, v in out.items()}, path.stat().st_size, "areas", (out["pairs/area"] > 0).mean(),
      (out["pairs/area"] < 0).sum(), "intersecting", out["rects/intersect"].mean(), "point tests",
      np.bincount(out["pairs/point_test"].ravel() + 1))
