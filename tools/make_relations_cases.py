"""Makes crates/homr-core/tests/data/relations.json and .npz: what native homr's staff_relations.py and
system_repair.py answer for random staffs and small random pages, with random answers of the networks, and for staffs
of recorded pages cut in two, with the real network. Those are private and go to the folder private/ there, which git
ignores; without recordings they are left out. Run with a Python that has homr a48efea and its models.

Usage: python tools/make_relations_cases.py <recordings folder>"""
import json
import random
import sys
import warnings
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import homr.main as main
import homr.model as M
import homr.staff_relations as R
import homr.system_repair as S
from homr.bounding_boxes import RotatedBoundingBox

recordings = Path(sys.argv[1])
core = Path(__file__).parent.parent / "crates/homr-core"
rng, rnd = np.random.default_rng(20261224), random.Random(20261224)
out, arrays = {}, {}
warnings.simplefilter("ignore", np.exceptions.RankWarning)
main.eprint = S.eprint = lambda *a: None


def keep(array):
    """Puts an array aside for the .npz file."""
    name = f"a{len(arrays)}"
    arrays[name] = np.ascontiguousarray(array)
    return {"array": name}


def write(folder):
    """Writes the cases so far and starts anew."""
    folder.mkdir(exist_ok=True)
    (folder / "relations.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf8", newline="\n")
    np.savez_compressed(folder / "relations.npz", **arrays)
    print(folder.name, *((folder / f"relations.{kind}").stat().st_size for kind in ("json", "npz")))
    out.clear()
    arrays.clear()


# A staff as numbers, so that the test makes the same: x of the first point, distance of the points, their number,
# y of the top line at the first point, unit size, slope per point. A grand staff is a pair of them. Each staff has a
# bar line at its start.
def single(spec):
    x, step, count, top, unit, slope = spec
    points = [M.StaffPoint(x + k * step, [top + i * unit + k * slope for i in range(5)], slope) for k in range(count)]
    staff = M.Staff(points)
    staff.add_symbol(M.BarLine(RotatedBoundingBox(((x, top + 2 * unit), (2.0, 4 * unit), 0.0), None)))
    return staff


def staff_of(spec):
    return single(spec[0]).merge(single(spec[1])) if isinstance(spec[0], (list, tuple)) else single(spec)


def described(s):
    ends = [[float(p.x), [float(y) for y in p.y], float(p.angle)] for p in (s.grid[0], s.grid[-1])]
    sizes = [float(v) for v in (s.min_x, s.max_x, s.min_y, s.max_y, s.average_unit_size)]
    return [s.is_grandstaff, len(s.grid), ends, sizes, [[float(v) for v in x.center] for x in s.symbols]]


def briefly(rows):
    """Systems whose staffs are those given or merged from them: enough to tell which they are."""
    return [[row.certain, [[s.is_grandstaff, len(s.grid), len(s.symbols), float(s.min_x), float(s.min_y),
                            float(s.max_y)] for s in row.staffs]] for row in rows]


def systems(rows):
    return [[row.certain, [described(s) for s in row.staffs]] for row in rows]


def number(low, high):
    return round(rnd.uniform(low, high), 2)


# NumPy
out["interp"] = []
for _ in range(40):
    xp = np.cumsum(rng.uniform(0.1, 9, rnd.randrange(1, 12))).tolist()
    fp = rng.uniform(-50, 50, len(xp)).tolist()
    x = [*rng.uniform(-5, xp[-1] + 5, 12).tolist(), *xp]
    out["interp"].append([xp, fp, x, np.interp(x, xp, fp).tolist()])
out["linspace"] = [[a, b, n, np.linspace(a, b, n).tolist()]
                   for a, b, n in [(0, 1, 64), (3.7, 88.1, 64), (5.0, -2.3, 7), (4.0, 4.0, 5), (0.1, 0.7, 2)]]
out["polyfit"] = []
for i in range(60):
    n = rnd.randrange(2, 40)
    x = np.sort(rng.uniform(0, 1900, 1) + rng.uniform(0, 300, n))
    if i % 10 == 9:
        x[:] = x[0]  # no line is the best one
    y = rng.uniform(-0.1, 0.1) * x + rng.uniform(0, 2500) + rng.normal(0, 1, n)
    out["polyfit"].append([x.tolist(), y.tolist(), np.polyfit(x, y, 1).tolist()])

# Pairs, joined pieces and groups, with random answers of the networks


class FakeSession:
    """Answers with random scores and remembers them with its input."""

    def __init__(self, classes):
        self.classes, self.calls = classes, []

    def run(self, _, inputs):
        n = len(inputs["crop"])
        logits = rng.normal(0, 3, (n, self.classes)).astype(np.float32)
        self.calls.append((inputs, logits))
        return [logits]


def fake_model(classes):
    model = R.StaffRelationModel.__new__(R.StaffRelationModel)
    model.session = FakeSession(classes)
    return model


def random_page(columns, rows, unit, width):
    """Rows of staffs or of pieces of staffs."""
    specs, top = [], number(30, 60)
    for _ in range(rows):
        x = float(rnd.randrange(20, 60))
        for piece in range(columns if rnd.random() < 0.6 else 1):
            own = round(unit * rnd.uniform(0.9, 1.1), 2)
            count = rnd.choice([1, 2, 6, 12]) if rnd.random() < 0.3 else rnd.randrange(8, 20)
            step = rnd.choice([5.0] * 9 + [4.9])
            specs.append((x + rnd.choice([0] * 9 + [0.3, 0.0004]), step, count,
                          round(top + rnd.uniform(-2, 2) * unit, 2), own, number(-0.3, 0.3)))
            x += float(int(count * step) + rnd.randrange(-15, 40))
            if x > width:
                break
        top += unit * rnd.uniform(6, 14)
    rnd.shuffle(specs)
    return specs


out["groupings"] = []
seen = Counter()
merge_grand_staff = R._merge_grand_staff


def counted_merge(upper, lower):
    common = {round(p.x) for p in upper.grid} & {round(p.x) for p in lower.grid}
    seen["merged" if len(common) >= 2 else "resampled"] += 1
    return merge_grand_staff(upper, lower)


R._merge_grand_staff = counted_merge
for _ in range(300):
    specs = random_page(rnd.choice([1, 2, 3]), rnd.randrange(1, 8), number(5, 14), 400)
    if rnd.random() < 0.2:
        specs = [(s[0] + rnd.choice([0, 1, 2, 2.5]), *s[1:]) for s in specs]
    staffs = [staff_of(s) for s in specs]
    horizontal = R.horizontal_pairs(staffs)
    features = [R.horizontal_pair_features(staffs[i], staffs[j]).tolist() for i, j in horizontal]
    pieces = rng.dirichlet([0.5, 0.5], len(horizontal)).astype(np.float32)
    joined = R.join_staff_pieces(staffs, horizontal, pieces)
    vertical = R.vertical_pairs(joined)
    relations = rng.dirichlet([0.4] * 3, len(vertical)).astype(np.float32)
    try:
        rows = R.group_staffs(joined, vertical, relations)
    except ValueError as e:
        assert "Can't merge points" in str(e)
        seen["error"] += 1
        rows = None
    out["groupings"].append([specs, horizontal, features, pieces.tolist(), [described(s) for s in joined], vertical,
                             relations.tolist(), rows and systems(rows)])
    seen.update(joined=len(staffs) - len(joined))
    seen.update(certain=sum(r.certain for r in rows), systems=len(rows),
                grand=sum(s.is_grandstaff for r in rows for s in r.staffs)) if rows else None
print("groupings", dict(seen))

out["pages"] = []
for i, (unit, color) in enumerate([(8.0, False), (11.0, False), (3.2, False), (6.0, True)]):
    specs = [(float(round(s[0])), 5.0, *s[2:]) for s in random_page(2, 3 if i == 0 else 2, unit, 260)]
    staffs = [staff_of(s) for s in specs]
    height = round(max(s.max_y for s in staffs) + 20)
    noise = cv2.GaussianBlur(rng.random((height, 300, 3 if color else 1)).astype(np.float32), (0, 0), 1.5)
    page = np.clip((noise - noise.mean()) * 900 + 150, 0, 255).astype(np.uint8)
    masks = [(cv2.GaussianBlur(rng.random((height, 300)).astype(np.float32), (0, 0), 2) > 0.52).astype(np.uint8)
             for _ in range(4)]
    predictions = M.InputPredictions(page, page, masks[0], masks[0], masks[1], masks[2], masks[3])
    R._models = {R.model_path: fake_model(3), R.horizontal_model_path: fake_model(2)}
    rows = main.group_staffs(predictions, staffs)
    calls = []
    for path in (R.horizontal_model_path, R.model_path):
        for inputs, logits in R._models[path].session.calls:
            calls.append([keep(inputs["crop"]), "features" in inputs and keep(inputs["features"]), keep(logits)])
    out["pages"].append([specs, keep(page), [keep(m) for m in masks], calls, systems(rows)])
    print("page", height, [arrays[c[0]["array"]].shape for c in calls])

# The repair of systems
seen = Counter()
for name in ("_regroup_by_pattern", "_convert_to_layout", "_drop_single_staff_at_end", "_fit_neighbors"):
    def wrap(name, original):
        def wrapped(staffs, *args):
            result = original(staffs, *args)
            seen[name] += result is not None and result is not staffs
            return result
        return wrapped
    setattr(S, name, wrap(name, getattr(S, name)))


def random_systems():
    """A page whose systems have the same layout, with faults of the detection. Lists of (certain, specs)."""
    pattern = rnd.choice([[0], [1], [1], [0, 1], [0, 1], [1, 0], [0, 0], [0, 0, 1], [1, 1], [0, 0, 0], [0, 1, 0]])
    unit, inner = 10.0, rnd.choice([5, 7, 9])
    between = inner if rnd.random() < 0.3 else inner + rnd.choice([2, 4, 6])
    fault = rnd.choice([0, 0.1, 0.3, 0.6])
    top, rows = 50.0, []

    def staff():
        nonlocal top
        x = 5.0 * rnd.randrange(3) + (rnd.choice([0.4, 0.0004, 300]) if rnd.random() < 0.02 else 0)
        spec = (x, 5.0, rnd.randrange(3, 7), round(top, 2), unit, 0.0)
        return spec

    for _ in range(rnd.randrange(1, 7)):
        row = []
        for is_grand in pattern:
            upper = staff()
            top += (4 + inner + rnd.choice([0, 0, 0.5, -0.5])) * unit
            if is_grand:
                lower = staff()
                row += [upper, lower] if rnd.random() < fault else [(upper, lower)]
                top += (4 + between) * unit
            elif rnd.random() < 0.95:
                row.append(upper)
        top += (between - inner + rnd.choice([0, 0, 1])) * unit
        rows.append(row)
    if rnd.random() < 0.1:
        rows.append([staff()])
    if rnd.random() < fault:
        rows.pop(rnd.randrange(len(rows)))
    # Faults of the grouping
    grouped = []
    for row in rows:
        if grouped and rnd.random() < fault / 2:
            grouped[-1] += row
        elif len(row) > 1 and rnd.random() < fault:
            k = rnd.randrange(1, len(row))
            grouped += [row[:k], row[k:]]
        elif rnd.random() < fault / 2:
            grouped += [[s] for s in row]
        elif row:
            grouped.append(row)
    sure = rnd.choice([0, 0, 0.3, 0.9])
    return [(len(row) > 1 and rnd.random() < sure, row) for row in grouped]


out["repairs"] = []
layouts = lambda rows: "|".join("".join("sG"[s.is_grandstaff] for s in r.staffs) for r in rows)
while len(out["repairs"]) < 1200:
    page = random_systems()
    try:
        rows = [M.MultiStaff([staff_of(s) for s in specs], [], certain) for certain, specs in page]
    except Exception:  # noqa: BLE001 - a grand staff without common points
        continue
    before = layouts(rows)
    kind = None
    try:
        after = S._ensure_same_number_of_staffs(rows)
        answer = briefly(after)
        kind = "changed" if layouts(after) != before else "same"
    except Exception as e:  # noqa: BLE001
        assert "merge" in str(e), e
        kind, answer = "error", None
    if kind == "same" and rnd.random() < 0.7:
        continue
    seen[kind] += 1
    out["repairs"].append([page, answer])
print("repairs", dict(seen))
write(core / "tests/data")

# The real network joins staffs of recorded pages which are cut in two
R._models = {}
out["pieces"] = []
folders = sorted(recordings.glob("*/photo/1"))
for page, index in [(0, 0), (7, 5)] if folders else []:
    folder = folders[page]
    recorded = json.loads((folder / "staffs.json").read_text())["staffs"]
    names = json.loads((folder / "filtered.json").read_text())["predictions"]
    npz = np.load(folder / "filtered.npz")
    predictions = M.InputPredictions(**{k: npz[v["array"]] for k, v in names.items() if k != "class"})
    staffs = [M.Staff([M.StaffPoint(p["x"], p["y"], p["angle"]) for p in s["grid"]]) for s in recorded]
    whole = staffs[index]
    cut = len(whole.grid) // 2
    pieces = [M.Staff(whole.grid[: cut - 3]), M.Staff(whole.grid[cut + 3:])]
    staffs = [*pieces, *staffs[:index], *staffs[index + 1:]]
    pairs = R.horizontal_pairs(staffs)
    unit = float(np.median([s.average_unit_size for s in staffs]))
    crops, features = R.horizontal_inputs(*R.page_channels(predictions, unit), staffs, pairs)
    probabilities = R.get_model(R.horizontal_model_path).predict(crops, features)
    joined = R.join_staff_pieces(staffs, pairs, probabilities)
    out["pieces"].append([str(folder.parent.parent.name), index, cut, pairs, keep(crops), keep(features),
                          keep(probabilities), [described(s) for s in joined]])
    print("pieces", pairs, probabilities, len(joined), "staffs from", len(staffs))
if folders:
    write(core / "tests/data/private")
