"""Makes crates/homr-core/tests/data/detection.npz: what native homr's steps from the segmentation to single staffs answer
for made-up input, chosen so that also what recorded photos rarely show is reached (noise, two pages side by side,
staffs without a clef or in two parts, clumps of noteheads). Prints the lines of homr that no case reached.
Run with a Python that has homr a48efea, on a processor with AVX2: the order NumPy sorts equal values in depends on it.

Usage: python tools/make_detection_cases.py [seed] [times as many cases] [file]
The test reads another file when DETECTION_CASES names it."""
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

import homr.find_peaks as F
import homr.main as H
import homr.noise_filtering as N
import homr.note_detection as D
import homr.segmentation.inference_segnet as I
import homr.staff_detection as S
from homr.debug import Debug
from homr.model import InputPredictions, Note

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261224
times = int(sys.argv[2]) if len(sys.argv) > 2 else 1
rng = np.random.default_rng(seed)
out = {}
for module in (H, N, D, S, I):
    module.eprint = lambda *a: None

# Which lines of homr run
modules = {m.__file__: m for m in (F, N, D, S)}
reached = {f: set() for f in modules}
monitoring = sys.monitoring
monitoring.use_tool_id(1, "lines")
monitoring.set_events(1, monitoring.events.LINE)


def on_line(code, line):
    if code.co_filename in reached:
        reached[code.co_filename].add(line)
    return monitoring.DISABLE


monitoring.register_callback(1, monitoring.events.LINE, on_line)

# Peaks, many of the same height. NaN stands for an option that is not given.
signals, answers, options = [], [], []
for i in range(400 * times):
    n = int(rng.integers(0, 40)) if i % 2 else int(rng.integers(40, 600))
    x = rng.integers(0, int(rng.integers(2, 12)), n) / 7
    some = [float(v) if rng.random() < 0.7 else None for v in (rng.uniform(0, 1), rng.uniform(0.5, 9), rng.uniform(0, 1))]
    signals.append(x)
    options.append([np.nan if v is None else v for v in some])
    answers.append(F.find_peaks(x, height=some[0], distance=some[1], prominence=some[2])[0].astype(np.int32))
out["peaks/lengths"] = np.array([[len(x), len(a)] for x, a in zip(signals, answers)], np.int32)
out["peaks/options"], out["peaks/signals"] = np.array(options), np.concatenate(signals)
out["peaks/answers"] = np.concatenate(answers)

# Noise in the staff mask
count = 0
for i in range(24 * times):
    h, w = (int(v) for v in rng.integers(20, 130, 2))
    staff = np.zeros((h, w), np.uint8)
    staff[:: int(rng.integers(5, 9))] = 1
    if i % 8 == 0:  # nearly all of the page is noisy
        staff[:] = rng.random((h, w)) < 0.2
    for _ in range(int(rng.integers(0, 5))):
        y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
        patch = staff[y:y + int(rng.integers(5, h)), x:x + int(rng.integers(5, w))]
        if rng.random() < 0.5:  # so noisy that the noise does not fit into 8 bits
            patch[:] = np.indices(patch.shape).sum(0) % 2
        else:
            patch[:] = rng.random(patch.shape) < rng.uniform(0.02, 0.5)
    color, gray = rng.integers(0, 256, (h, w, 3), np.uint8), rng.integers(0, 256, (h, w), np.uint8)
    p = InputPredictions(color, gray, gray, gray, staff, gray, gray)
    r = N.filter_predictions(p, Debug(color, "x", False))
    count += r is not p
    out[f"noise/{i}/staff"], out[f"noise/{i}/color"], out[f"noise/{i}/gray"] = staff, color, gray
    kept = (r.preprocessed == gray) & (r.original == color).all(2) & (r.staff == staff)
    zero = (r.preprocessed == 0) & (r.original == 0).all(2) & (r.staff == 0) & (r.notehead == 0)
    assert (kept | zero).all()
    out[f"noise/{i}/kept"] = kept.astype(np.uint8)
    out[f"noise/{i}/filtered_staff"] = S.make_lines_stronger(r.staff, (1, 2))
print("pages with noise", count)


# Tiles: a network whose scores are small whole numbers, many of them equal
class Network:
    def __init__(self):
        self.tiles = 0

    def run(self, batch):
        y, x = np.indices(batch.shape[2:])
        assert batch.dtype == np.float32
        result = []
        for tile in batch:
            assert (tile == tile[0]).all()
            v = tile[0].astype(np.int64)
            result.append([(v * (c + 3) + 7 * c * x + 5 * c * y + 11 * c * self.tiles) % 17 for c in range(6)])
            self.tiles += 1
        return np.array(result, np.float32)


for i, (h, w) in enumerate([(700, 1000), (320, 320), (321, 640), (100, 700), (650, 90), (1, 1)]):
    page = (np.add.outer(np.arange(h) // 9 * 31, np.arange(w) // 7 * 17) % 256).astype(np.uint8)
    I._segnet_inference = Network()
    masks = I.inference(page, False, 8, 320, 320)
    classes = np.zeros((h, w), np.uint8)
    for mask, c in zip(masks, (4, 5, 1, 2, 3)):
        classes[mask > 0] = c
    out[f"tiles/{i}/page"], out[f"tiles/{i}/classes"] = page, classes


# Whole pages
def draw_staff(m, x0, x1, top, unit, slope, bend, gaps, clef=True, notes=8, bars=2):
    """A staff with its symbols, bent and with gaps."""
    middle = (x0 + x1) / 2
    y_at = lambda x, line: top + line * unit + slope * (x - middle) + bend * ((x - middle) / 300) ** 2
    thickness = int(rng.integers(2, 4))
    for line in range(5):
        xs = np.arange(x0, x1, 4)
        points = np.stack([xs, y_at(xs, line)], 1).round().astype(np.int32)
        cv2.polylines(m["staff"], [points], False, 1, thickness)
        for _ in range(int(rng.integers(0, 4))):
            gap = int(rng.integers(x0, x1))
            m["staff"][int(top - 40):int(top + 5 * unit + 40), gap:gap + int(rng.integers(2, 6))] = 0
    for start, stop in gaps:
        band = np.s_[int(top - 60):int(top + 4 * unit + 60), start:stop]
        m["staff"][band] = 0
        if rng.random() < 0.7:
            cv2.rectangle(m["symbols"], (start, int(y_at(start, 0))), (stop, int(y_at(start, 4))), 1, -1)
    if clef:
        x = x0 + int(rng.integers(5, 20))
        cv2.rectangle(m["clefs_keys"], (x, int(y_at(x, -0.5))), (x + int(1.8 * unit), int(y_at(x, 4.4))), 1, -1)
    for x in rng.integers(x0 + 30, max(x1 - 5, x0 + 31), bars):
        x = int(x)
        cv2.line(m["stems_rest"], (x, round(y_at(x, 0))), (x + int(rng.integers(-1, 2)), round(y_at(x, 4))), 1, 3)
    for x in rng.integers(x0 - 10, x1, notes):
        x, y = int(x), y_at(int(x), float(rng.integers(-6, 15)) / 2)
        size = int(0.62 * unit), int(0.45 * unit)
        cv2.ellipse(m["notehead"], (x, int(y)), size, -20, 0, 360, 1, -1)
        kind = rng.random()
        if kind < 0.25:  # beside it another one
            cv2.ellipse(m["notehead"], (x + int(1.1 * unit), int(y + unit / 2)), size, -20, 0, 360, 1, -1)
        elif kind < 0.45:  # and below
            cv2.ellipse(m["notehead"], (x, int(y + 0.9 * unit)), size, -20, 0, 360, 1, -1)
        if rng.random() < 0.7:
            up = rng.random() < 0.5
            sx = x + size[0] if up else x - size[0]
            cv2.line(m["stems_rest"], (sx, int(y)), (sx, int(y + (-3.2 if up else 3.2) * unit)), 1, 2)


def random_page(kind):
    h, w = int(rng.integers(420, 620)), int(rng.integers(700, 1000))
    m = {n: np.zeros((h, w), np.uint8) for n in ("notehead", "symbols", "staff", "clefs_keys", "stems_rest")}
    unit, slope = rng.uniform(9.5, 13), rng.uniform(-0.05, 0.05)
    notes = 0 if kind in ("no notes", "nothing") else int(rng.integers(3, 12))
    top, number = 30 + rng.uniform(0, 30), 0
    while kind != "nothing" and top + 4 * unit < h + 10:
        x0, x1 = int(rng.integers(15, 60)), int(w - rng.integers(15, 60))
        if kind == "edge":
            x0, x1 = int(rng.integers(-20, 5)), w + int(rng.integers(-3, 20))
        same = dict(unit=unit * rng.uniform(0.98, 1.02), slope=slope, bend=rng.uniform(-14, 14), notes=notes)
        gaps = []
        if kind == "parts" and rng.random() < 0.7:
            start = int(rng.integers(w // 3, w // 2))
            gaps = [(start, start + int(rng.uniform(5.5, 14) * unit))]
        clef = not (kind == "no clef" and number == 1)
        if kind in ("two pages", "neighbor"):
            split = w // 2 if kind == "two pages" else int(0.72 * w)
            end = split - 25
            draw_staff(m, 15, end, top, gaps=gaps, **same)
            draw_staff(m, end + int(rng.uniform(3, 7) * unit), w, top + rng.uniform(-8, 8), gaps=[], **same)
        else:
            # Away from the column of the clefs, where homr looks for lines too
            draw_staff(m, x0 if clef else 130, x1, top, gaps=gaps, clef=clef, bars=2 if clef else 0, **same)
        number += 1
        top += unit * rng.uniform(9, 13)
    if kind == "messy":
        for _ in range(int(rng.integers(3, 9))):  # lines across the staffs, and lines more than five
            x, y, length = int(rng.integers(0, w)), int(rng.integers(0, h)), int(rng.integers(30, 400))
            end = x + length, int(y + length * rng.choice([slope, rng.uniform(-0.3, 0.3)]))
            cv2.line(m["staff"], (x, y), end, 1, 2)
        for _ in range(30):  # noteheads too small, too large or bent around nothing
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            size = [(2, 2), (int(0.3 * unit), int(0.2 * unit)), (int(2.5 * unit), 2), (3, int(1.7 * unit)),
                    (int(2 * unit), int(1.5 * unit))][int(rng.integers(0, 5))]
            cv2.ellipse(m["notehead"], (x, y), size, 0, 0, int(rng.choice([90, 200, 360])), 1, int(rng.choice([-1, 2])))
        for _ in range(4):  # clefs and bar lines off the staffs
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            cv2.rectangle(m["clefs_keys"], (x, y), (x + 22, y + int(rng.integers(40, 90))), 1, -1)
            cv2.line(m["stems_rest"], (x + 40, y), (x + 42, y + int(rng.integers(35, 160))), 1, 3)
    return m


def in_a_new_process(f):
    """OpenCV has random numbers for each thread: a new thread starts with those of a new process."""
    result = []
    thread = threading.Thread(target=lambda: result.append(f()))
    thread.start()
    thread.join()
    return result[0]


def detect(m):
    blank = np.zeros_like(m["staff"])
    p = InputPredictions(original=blank, preprocessed=blank, **m)
    H.load_and_preprocess_predictions = lambda *a: (p, Debug(blank, "x", False), None)
    config = type("Config", (), dict(enable_debug=False, enable_cache=False, segnet_use_gpu=False))
    try:
        return H.detect_single_staffs("x", config).staffs
    except (H.NoStaffDetectedError, IndexError) as e:
        return type(e).__name__


flat = lambda b: [*b.box[0], *b.box[1], b.box[2]] if b is not None else [np.nan] * 5
kinds = ["plain", "parts", "no clef", "two pages", "neighbor", "no notes", "edge", "messy"] * 4 * times + ["nothing"]
for i, kind in enumerate(kinds):
    m = random_page(kind)
    staffs = in_a_new_process(lambda: detect(m))
    # The five masks in one, a bit for each
    out[f"pages/{i}/masks"] = sum(m[n] << bit for bit, n in enumerate(sorted(m)))
    points, symbols = [], []
    for s in staffs if isinstance(staffs, list) else []:
        points.append([[p.x, *p.y, p.angle, p.average_unit_size] for p in s.grid])
        for b in s.symbols:
            note = [0] * 7
            if isinstance(b, Note):
                note = [b.position, *flat(b.stem), 0 if b.stem is None else 1 + ("DOWN" in str(b.stem_direction))]
            symbols.append([len(points) - 1, isinstance(b, Note), *b.center, *flat(b.box), *note])
    out[f"pages/{i}/lengths"] = np.array([len(p) for p in points], np.int32)
    out[f"pages/{i}/points"] = np.array(sum(points, []), np.float64).reshape(-1, 8)
    out[f"pages/{i}/symbols"] = np.array(symbols, np.float64).reshape(-1, 16)
    print(kind, staffs if isinstance(staffs, str) else [(len(s.grid), len(s.symbols)) for s in staffs], flush=True)

path = Path(__file__).parent.parent / "crates/homr-core/tests/data/detection.npz"
if len(sys.argv) > 3:
    path = Path(sys.argv[3])
np.savez_compressed(path, **out)
print(path.stat().st_size, "bytes")
for file, module in modules.items():
    def lines_of(code):
        yield from (line for _, _, line in code.co_lines() if line)
        for c in code.co_consts:
            if hasattr(c, "co_lines"):
                yield from lines_of(c)
    source = Path(file).read_text(encoding="utf8").splitlines()
    top = compile("\n".join(source), file, "exec")
    missing = sorted({n for c in top.co_consts if hasattr(c, "co_lines") for n in lines_of(c)} - reached[file])
    for n in missing:
        if not source[n - 1].strip().startswith(("def ", "class ", '"""')):
            print(Path(file).name, n, source[n - 1])
