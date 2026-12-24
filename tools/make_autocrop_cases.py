"""Makes crates/homr-core/tests/data/autocrop.npz: small synthetic photos and what native homr's autocrop answers, chosen
so that every branch is reached. Run with a Python that has homr a48efea."""
from pathlib import Path
import cv2, numpy as np
import homr.autocrop as A

out, seen = {}, {}
trace = {}
keep, fill = A._keep_sides_with_paper, A._remove_surroundings

def traced_keep(img, box, c):
    trace["box"], trace["kept"] = box, keep(img, box, c)
    return trace["kept"]

def traced_fill(crop, sheet, paper):
    r = fill(crop, sheet, paper)
    trace["filled"] = bool((r != crop).any())
    return r

A._keep_sides_with_paper, A._remove_surroundings = traced_keep, traced_fill

def photo(rng):
    """Paper with staff lines on a desk; each side of the paper meets the desk, a shadow or the border."""
    h, w = (int(v) for v in rng.integers(110, 190, 2))
    dark = rng.random() < 0.2
    paper = np.clip(rng.uniform(16, 28) if dark else rng.uniform(140, 250) * rng.uniform(0.95, 1.05, 3), 0, 255)
    desk = np.clip(rng.uniform(20, 100) * rng.uniform(0.3, 1.7, 3), 0, 255)
    if dark:
        desk[:] = -30  # black, which only a threshold below zero takes for paper
        paper = paper * np.array([1, 0.4, 1.6])  # and coloured, as black would pass for paper in a shadow
    y, x = np.mgrid[0:h, 0:w]
    img = np.empty((h, w, 3), np.float32)
    img[:] = desk
    img += ((x // 7 + y // 5) % 4 * 6)[..., None]
    share = rng.uniform(0.05, 0.3, 4) * (rng.random(4) < 0.6)
    if rng.random() < 0.25:  # near the smallest paper that is cropped to
        share[1] = 1 - share[0] - (0.25 + (8 + rng.integers(-2, 3)) / w)
    x0, x1, y0, y1 = int(share[0] * w), round((1 - share[1]) * w), int(share[2] * h), round((1 - share[3]) * h)
    tilt = int(rng.integers(-9, 10))
    sheet = np.zeros((h, w), np.uint8)
    cv2.fillPoly(sheet, [np.array([[x0 + tilt, y0], [x1, y0 + tilt], [x1 - tilt, y1], [x0, y1 - tilt]], np.int32)], 1)
    img[sheet > 0] = paper
    for top in range(int(rng.integers(8, 25)), h, 40):
        for line in range(5):
            if (top + line * 4) < h:
                row = img[top + line * 4]
                row[sheet[top + line * 4] > 0] = 15
    if rng.random() < 0.6:  # a shadow over one side
        side = int(rng.integers(0, 4))
        n = int(rng.uniform(0.1, 0.25) * (w if side < 2 else h))
        part = [np.s_[:, :n], np.s_[:, w - n:], np.s_[:n], np.s_[h - n:]][side]
        img[part] *= 0.6
    return np.clip(img, 0, 255).astype(np.uint8)

def branches(img, result):
    # A dominant colour under 30 puts the threshold below zero: everything is paper then.
    dark = ["dark"] * (int(np.argmax(np.bincount(img[..., 0].ravel(), minlength=256))) < 30)
    if "box" not in trace:
        return ["unchanged_early"] + dark
    b, k = trace["box"], trace["kept"]
    if "filled" not in trace:
        return ["unchanged_paper"] + dark
    sides = [b[0] > k[0], b[1] > k[1], b[0] + b[2] < k[0] + k[2], b[1] + b[3] < k[1] + k[3]]
    names = [f"kept_{n}" for n, s in zip(("left", "top", "right", "bottom"), sides) if s]
    names += ["filled" if trace["filled"] else "not_filled"]
    names += ["offset_x"] * (result[1][0] > 0) + ["offset_y"] * (result[1][1] > 0)
    return names + dark

wanted = dict(unchanged_early=5, unchanged_paper=4, kept_left=4, kept_top=4, kept_right=4, kept_bottom=4, filled=12,
              not_filled=2, offset_x=10, offset_y=10, dark=3)
n = 0
special = [np.full((40, 30, 3), 0, np.uint8), np.full((40, 30, 3), 255, np.uint8), np.full((1, 1, 3), 90, np.uint8)]
for seed in range(3000):
    img = special[seed] if seed < len(special) else photo(np.random.default_rng([20261223, seed]))
    trace.clear()
    result = A.autocrop_with_offset(img)
    names = branches(img, result)
    if seed >= len(special) and not any(seen.get(b, 0) < wanted[b] for b in names):
        if all(seen.get(b, 0) >= m for b, m in wanted.items()):
            break
        continue
    for b in names:
        seen[b] = seen.get(b, 0) + 1
    out[f"{n}/input"] = img
    out[f"{n}/top_left"] = np.array(result[1], np.int32)
    if result[0] is not img:
        out[f"{n}/crop"] = np.ascontiguousarray(result[0])
    n += 1
path = Path(__file__).parent.parent / "crates/homr-core/tests/data/autocrop.npz"
path.parent.mkdir(exist_ok=True)
np.savez_compressed(path, **out)
print(n, "cases,", seed, "tried,", path.stat().st_size, "bytes", seen)
