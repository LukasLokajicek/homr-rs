"""Makes crates/homr-cv/tests/data/page_cases.npz: what OpenCV answers for the functions homr calls after preparing the
page. Needs opencv-python 5.1.0, as homr a48efea installs it, on x86, where some of them come from Intel's IPP.

    make_cv_page_cases.py [output [times]]   more cases for a one-off check: HOMR_CV_PAGE_CASES=output cargo test
"""
import sys
from pathlib import Path
import cv2, numpy as np

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "crates/homr-cv/tests/data/page_cases.npz"
times = int(sys.argv[2]) if len(sys.argv) > 2 else 1
rng = np.random.default_rng(20261224 + times)
out, n = {}, {}

def put(kind, **arrays):
    i = n[kind] = n.get(kind, -1) + 1
    for k, v in arrays.items():
        out[f"{kind}/{i}/{k}"] = np.ascontiguousarray(v)

ints = lambda *v: np.array(v, np.int32)
size = lambda lo, hi: tuple(int(v) for v in rng.integers(lo, hi, 2))
noise = lambda h, w, *c: rng.integers(0, 256, (h, w, *c), np.uint8)
as_floats = lambda img: img.astype(np.float32) / 255  # the test does the same
flat = lambda contours: dict(
    lengths=np.array([len(c) for c in contours], np.int32),
    points=(np.concatenate(contours).reshape(-1, 2) if contours else np.zeros((0, 2))).astype(np.int32))

def blobs(h, w):
    """Areas of random size with holes, islands in holes and single pixels."""
    img = rng.random((h, w)).astype(np.float32)
    s = float(rng.choice([0, 0.6, 1.0, 2.0, 4.0]))
    if s:
        img = cv2.GaussianBlur(img, (0, 0), s)
    return (img > np.quantile(img, rng.uniform(0.2, 0.9))).astype(np.uint8)

def smooth(h, w):
    """Like a photo: neighbours are alike."""
    img = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 3)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

def page(h, w, c=1):
    """A picture of page size that the test makes itself (fn page there)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    planes = [((x * x * 3 + y * (x >> 3) + y * y * 5 + 40 * i) >> 6) & 255 for i in range(c)]
    return np.stack(planes, -1).astype(np.uint8).reshape((h, w) if c == 1 else (h, w, c))

def digest(a):
    """One number for all values of an 8-bit image (fn digest there)."""
    v = a.ravel().astype(np.uint64)
    factors = np.arange(1, len(v) + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    return np.array([np.sum((v + np.uint64(1)) * (factors ^ (factors >> np.uint64(29))))], np.uint64).view(np.int32)

SAMPLE = 997  # every so many values of a large result

shapes = {0: cv2.MORPH_RECT, 1: cv2.MORPH_CROSS, 2: cv2.MORPH_ELLIPSE}
for h in range(1, 11):
    for w in range(1, 11):
        put("element", **{str(k): cv2.getStructuringElement(s, (w, h)) for k, s in shapes.items()})
for i in range(36 * times):
    h, w = size(1, 60)
    kind, kernel_size = [(2, (5, 3)), (2, (9, 3)), (2, (1, 2)), (0, (10, 1)), (0, (1, 10)), (3, size(1, 9))][i % 6]
    kernel = cv2.getStructuringElement(shapes[kind], kernel_size) if kind < 3 else rng.integers(0, 2, kernel_size, np.uint8)
    kernel[0, 0] |= not kernel.any()
    shape = (h, w, 3) if i % 5 == 4 else (h, w)
    img = rng.integers(0, 256, shape, np.uint8) if i % 2 else (rng.random(shape) < 0.6).astype(np.uint8)
    f = as_floats(img)
    put("morph", input=img, kernel=kernel, dilate=cv2.dilate(img, kernel), erode=cv2.erode(img, kernel),
        close=cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel), close2=cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=2),
        dilate_f=cv2.dilate(f, kernel), erode_f=cv2.erode(f, kernel), close_f=cv2.morphologyEx(f, cv2.MORPH_CLOSE, kernel))
for i in range(40 * times):
    img = [noise, smooth, blobs, lambda h, w: np.full((h, w), rng.integers(0, 256), np.uint8)][i % 4](*size(1, 70))
    t, inverted = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    put("otsu", input=img, t=ints(t), output=inverted)
for t in (-30, -1, 0, 97, 254, 255, 300):
    img = noise(20, 31)
    f = rng.integers(0, 512, (20, 31)).astype(np.float32) / 2 - 30
    put("threshold", input=img, floats=f, t=ints(t), inverted=cv2.threshold(img, t, 255, cv2.THRESH_BINARY_INV)[1],
        output_f=cv2.threshold(f, t, 7, cv2.THRESH_BINARY)[1])
for i in range(10 * times):
    h, w = size(1, 40)
    img, mask = noise(h, w, 3) if i % 2 else noise(h, w), blobs(h, w)
    put("masked", input=img, mask=mask, output=cv2.bitwise_and(img, img, mask=mask))
for i in range(90 * times):
    img = blobs(*size(1, 80))
    put("contours", input=img, **{f"{name}_{k}": v for name, mode in (("tree", cv2.RETR_TREE), ("list", cv2.RETR_LIST))
                                  for k, v in flat(cv2.findContours(img, mode, cv2.CHAIN_APPROX_SIMPLE)[0]).items()})
for i in range(150 * times):
    h, w = size(1, 60)
    reach = 0 if i % 2 else 30
    k = 3 if i % 3 else int(rng.integers(1, 9))
    pts = np.stack([rng.integers(-reach, w + reach, k), rng.integers(-reach, h + reach, k)], 1).astype(np.int32)
    put("convex", points=pts, output=cv2.fillConvexPoly(np.zeros((h, w), np.uint8), pts, 255))
for i in range(30 * times):
    img = noise(*size(1, 40))
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]) if i % 2 else rng.integers(-9, 9, size(1, 8))
    put("filter", input=img, kernel=kernel.astype(np.int32), output=cv2.filter2D(img, cv2.CV_64F, kernel))
for i in range(72 * times):
    h, w = size(1, 70)
    img = noise(h, w, 3) if i % 4 == 3 else noise(h, w)
    if i % 6 < 2: th, tw = size(1, 90)                                       # any size
    elif i % 6 < 4: th, tw = int(rng.integers(1, h + 1)), int(rng.integers(1, w + 1))  # smaller
    else:                                                                    # smaller by whole numbers
        s = (2, 2) if i % 12 == 4 else size(1, 6)
        th, tw = size(1, 16)
        img = noise(th * s[0], tw * s[1], *img.shape[2:])
    put("resize", input=img, linear=cv2.resize(img, (tw, th)), area=cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA))
    if i % 5 == 0:
        # OpenCV's own code, as IPP rounds the positions: up to 1.5e-4 from it on a page.
        cv2.ipp.setUseIPP(False)
        f = as_floats(img)
        put("resize_f", input=img, linear=cv2.resize(f, (tw, th)), area=cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA))
        cv2.ipp.setUseIPP(True)

def triangle():
    """Two triangles as staff_dewarping.py cuts them out."""
    h, reach = int(rng.integers(6, 50)), 9
    if rng.random() < 0.5:
        src = np.array([[0, rng.integers(0, reach)], [80, rng.integers(0, reach)], [rng.choice([0, 80]), h + reach]], np.float32)
        dst = src.copy()
        dst[:2, 1] = 4
    else:
        src = rng.integers(0, 80, (3, 2)).astype(np.float32)
        dst = (src + rng.integers(-reach, reach, (3, 2))).astype(np.float32)
    if min(abs(np.linalg.det(np.c_[t, np.ones(3)])) for t in (src, dst)) < 20:
        return triangle()
    return src, dst

for i in range(80 * times):
    src, dst = triangle() if i % 10 else (rng.integers(0, 4, (3, 2)).astype(np.float32), rng.normal(0, 90, (3, 2)).astype(np.float32))
    if i % 10 == 5:
        src, dst = src + rng.random((3, 2)).astype(np.float32), dst + rng.random((3, 2)).astype(np.float32)
    m = cv2.getAffineTransform(src, dst)
    put("affine", src=src, dst=dst, output=m, inverse=cv2.invertAffineTransform(m), bounds=ints(*cv2.boundingRect(dst.reshape(-1, 1, 2))))
for i in range(81 * times):
    fill = int(rng.choice([1, 255]))
    if i % 3 == 0:
        s = rng.uniform(0.4, 1.6)  # as number_recognition.py cuts out numbers
        m = np.array([[s, 0, 32 - rng.uniform(0, 60) * s], [0, s, 15 - rng.uniform(0, 40) * s]], np.float32)
        img, (h, w) = noise(40, 60), (32, 64)
        flags = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    else:
        src, dst = triangle()
        (sx, sy, sw, sh), (dx, dy, w, h) = cv2.boundingRect(src.reshape(-1, 1, 2)), cv2.boundingRect(dst.reshape(-1, 1, 2))
        m = cv2.getAffineTransform(src - np.array([sx, sy], np.float32), dst - np.array([dx, dy], np.float32))
        img, flags = noise(sh, sw), cv2.INTER_LINEAR
    put("warp", input=img, m=m.astype(np.float64), fill=ints(fill),
        output=cv2.warpAffine(img, m, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=fill))
for i in range(20 * times):
    h, w = size(1, 30)
    th, tw = size(1, 30)
    c = (1, 3, 4, 5)[i % 4]  # not 2, see remap in warp.rs
    img = noise(h, w, c)
    mx = (rng.random((th, tw)) * (w + 4) - 2).astype(np.float32)
    my = (rng.random((th, tw)) * (h + 4) - 2).astype(np.float32)
    if i % 5 == 0:
        mx, my = np.rint(mx * 2) / 2, np.rint(my * 2) / 2
    # As staff_relations.py does: at most four channels at once.
    parts = [cv2.remap(as_floats(img)[..., k:k + 4], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(th, tw, -1)
             for k in range(0, c, 4)]
    put("remap", input=img, x=mx, y=my, output=np.concatenate(parts, -1))
for i in range(30 * times):
    # Points as homr gives them, in lines across the image, or anywhere; some twice.
    if i % 2:
        w, h, step = int(rng.integers(100, 1400)), int(rng.integers(40, 400)), 80
        rows = [np.stack([xs := np.arange(2, w, step), 2 + r * (h // 6) + rng.integers(-5, 6, len(xs))], 1) for r in range(6)]
        rows = [np.concatenate([[[0, r[0][1]]], r, [[w, r[-1][1]]]]) for r in rows]
        pts = np.concatenate([[[0, 0], [w, 0]], *rows, [[0, h], [w, h]]]).astype(np.float32)
    else:
        pts = rng.integers(0, int(rng.choice([4, 12, 300])), (int(rng.integers(3, 60)), 2)).astype(np.float32)
        if i % 4: pts += rng.random(pts.shape).astype(np.float32)
    x, y, w, h = cv2.boundingRect(pts.reshape(-1, 1, 2))
    rect = (x - 10, y - 10, w + 20, h + 20)
    s = cv2.Subdiv2D(rect)
    for p in pts:
        s.insert((float(p[0]), float(p[1])))
    t = s.getTriangleList()
    put("delaunay", rect=ints(*rect), points=pts, output=np.array(t, np.float32).reshape(-1, 6))

# Page size. Only a digest or a sample of the result is stored.
H, W = 2715, 1920
gray, bgr = page(H, W), page(H, W, 3)
# In blocks: OpenCV needs minutes for hundreds of thousands of contours.
binary = (np.kron(page(H // 15, W // 15), np.ones((15, 15), np.uint8)) > 128).astype(np.uint8)
binary[::40, ::7] ^= 1
ellipse = lambda w, h: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, h))
trees = [cv2.findContours(binary, mode, cv2.CHAIN_APPROX_SIMPLE)[0] for mode in (cv2.RETR_TREE, cv2.RETR_LIST)]
put("page", size=ints(H, W), otsu=ints(cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[0]),
    opened=digest(cv2.dilate(cv2.erode(binary, ellipse(5, 3)), ellipse(9, 3))),
    thick=digest(cv2.dilate(binary, ellipse(1, 2))),
    noise=np.array([np.abs(cv2.filter2D(gray, cv2.CV_64F, np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]))).sum()]),
    **{f"{k}_{name}": v for name, c in zip(("tree", "list"), trees)
       for k, v in (("count", ints(len(c))), ("points", digest((np.concatenate(c) & 255).astype(np.uint8))))},
    **{f"{k}_{tw}": digest(cv2.resize(img, (tw, th), interpolation=mode)) for tw, th in ((1279, 1808), (960, 1357), (2201, 3111), (480, 679))
       for k, img, mode in (("linear", gray, cv2.INTER_LINEAR), ("linear3", bgr, cv2.INTER_LINEAR), ("area", gray, cv2.INTER_AREA))})
m = np.array([[0.98, 0.031, -11.3], [-0.027, 1.013, 8.21]])
straight = np.array([[0.713, 0, -200.4], [0, 0.713, -301.7]])
ys, xs = np.mgrid[0:700, 0:1000].astype(np.float32)
mx, my = xs * 1.93 + ys * 0.05 - 3, ys * 3.9 - xs * 0.02 + 2
put("page_warp", size=ints(H, W), m=m, straight=straight,
    warped=cv2.warpAffine(gray, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255).ravel()[::SAMPLE],
    scaled=cv2.warpAffine(gray, straight, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=255).ravel()[::SAMPLE],
    remapped=cv2.remap(as_floats(bgr), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()[::SAMPLE])

np.savez_compressed(path, **out)
print({k: v + 1 for k, v in n.items()}, path.stat().st_size)
