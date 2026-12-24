"""Makes crates/homr-cv/tests/data/cases.npz: what OpenCV and Pillow answer to random small inputs, which homr-cv must
answer the same. Needs opencv-python 5.1.0 and Pillow 13.0.0, as homr a48efea installs them."""
from pathlib import Path
import cv2, numpy as np
from PIL import Image

rng = np.random.default_rng(20261223)
out, n = {}, {}

def put(kind, **arrays):
    i = n[kind] = n.get(kind, -1) + 1
    for k, v in arrays.items():
        out[f"{kind}/{i}/{k}"] = np.ascontiguousarray(v)

def flat(contours):
    pts = [c.reshape(-1, 2) for c in contours]
    return dict(lengths=np.array([len(p) for p in pts], np.int32),
                points=(np.concatenate(pts) if pts else np.zeros((0, 2))).astype(np.int32))

size = lambda lo, hi: tuple(int(v) for v in rng.integers(lo, hi, 2))

for _ in range(12):
    img = rng.integers(0, 256, (*size(1, 60), 3), np.uint8)
    put("gray", input=img, output=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    put("blur", input=img, output=cv2.blur(img, (7, 7)))
for t in (-30, -1, 0, 100, 254, 255, 300):
    img = rng.integers(0, 256, (20, 31), np.uint8)
    put("threshold", input=img, t=np.array([t], np.int32), output=cv2.threshold(img, t, 255, cv2.THRESH_BINARY)[1])

def blobs(h, w):
    """Areas of random size with holes, islands in holes and single pixels."""
    img = rng.random((h, w)).astype(np.float32)
    s = float(rng.choice([0, 0.6, 1.0, 2.0, 4.0]))
    if s:
        img = cv2.GaussianBlur(img, (0, 0), s)
    return (img > np.quantile(img, rng.uniform(0.2, 0.9))).astype(np.uint8) * 255

for _ in range(60):
    img = blobs(*size(1, 70))
    put("morph", input=img,
        close7=cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)),
        erode9=cv2.morphologyEx(img, cv2.MORPH_ERODE, np.ones((9, 9), np.uint8)),
        dilate5=cv2.dilate(img, np.ones((5, 5), np.uint8)),
        dilate4x3=cv2.dilate(img, np.ones((3, 4), np.uint8)),
        erode4x3=cv2.erode(img, np.ones((3, 4), np.uint8)))
for _ in range(200):
    img = blobs(*size(1, 70))
    cs = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    put("contours", input=img, area=np.array([cv2.contourArea(c) for c in cs], np.float64),
        rect=np.array([cv2.boundingRect(c) for c in cs], np.int32).reshape(-1, 4),
        **flat(cs), **{f"hull_{k}": v for k, v in flat([cv2.convexHull(c) for c in cs]).items()})
for i in range(200):
    # Few points on a small grid give lines, equal points and points on one line.
    pts = rng.integers(0, int(rng.choice([2, 4, 10, 100])), (int(rng.integers(1, 30)), 2)).astype(np.int32)
    put("hull", input=pts, output=cv2.convexHull(pts).reshape(-1, 2).astype(np.int32))
for i in range(300):
    h, w = size(1, 60)
    reach = 0 if i % 2 else 40
    pts = np.stack([rng.integers(-reach, w + reach, k := int(rng.integers(1, 12))), rng.integers(-reach, h + reach, k)], 1).astype(np.int32)
    img = np.ones((h, w), np.uint8)
    cv2.fillPoly(img, [pts], 0)
    put("fill", points=pts, output=img)
for i in range(60):
    # Several polygons at once: where two overlap, the area is not filled.
    h, w = size(5, 60)
    several = [np.stack([rng.integers(-5, w + 5, k := int(rng.integers(3, 7))), rng.integers(-5, h + 5, k)], 1).astype(np.int32)
               for _ in range(int(rng.integers(2, 6)))]
    img = np.ones((h, w), np.uint8)
    cv2.fillPoly(img, several, 0)
    put("fills", lengths=np.array([len(p) for p in several], np.int32), points=np.concatenate(several), output=img)
for i in range(60):
    h, w = size(1, 90)
    img = rng.integers(0, 256, (h, w, 3) if i % 3 else (h, w), np.uint8)
    if i % 4 == 0:
        img = (img > 127).astype(np.uint8) * 255  # overshoots on both ends
    th, tw = size(1, 120)
    if i % 10 == 1: th = h
    if i % 10 == 2: tw = w
    put("resample", input=img, output=np.array(Image.fromarray(img).resize((tw, th), Image.Resampling.BICUBIC)))
for i in range(30):
    h, w = size(16, 150)
    if i % 3 == 0: h, w = h // 8 * 8, w // 8 * 8
    if i % 3 == 1: h = h // 8 * 8
    img = np.clip(rng.normal(rng.uniform(40, 220), rng.uniform(3, 60), (h, w)), 0, 255).astype(np.uint8)
    put("clahe", input=img, output=cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8)).apply(img))

path = Path(__file__).parent.parent / "crates/homr-cv/tests/data/cases.npz"
np.savez_compressed(path, **out)
print(n, path.stat().st_size)
