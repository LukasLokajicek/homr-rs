"""Makes crates/homr-core/tests/data/numbers.json and .npz: what native homr's number_recognition.py answers with its
real network for the staff images of the recordings, as they are and as single staffs with rests put in, and for
random small staff images with random answers of the network. Those of the recordings are private and go to the folder
private/ there, which git ignores. Run with a Python that has homr a48efea and its model. Without recordings only
random cases are made, and others than with them.

Usage: python tools/make_numbers_cases.py <recordings folder>"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import homr.model as M
import homr.number_recognition as N
from homr.bounding_boxes import RotatedBoundingBox
from homr.transformer.vocabulary import EncodedSymbol

recordings = Path(sys.argv[1])
core = Path(__file__).parent.parent / "crates/homr-core"
rng, rnd = np.random.default_rng(20261224), random.Random(20261224)
out, arrays = {}, {}
N.eprint = lambda *a: None


def keep(array):
    """Puts an array aside for the .npz file."""
    name = f"a{len(arrays)}"
    arrays[name] = np.ascontiguousarray(array)
    return {"array": name}


def write(folder):
    """Writes the cases so far and starts anew."""
    folder.mkdir(exist_ok=True)
    (folder / "numbers.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf8", newline="\n")
    np.savez_compressed(folder / "numbers.npz", **arrays)
    print(folder.name, *((folder / f"numbers.{kind}").stat().st_size for kind in ("json", "npz")))
    out.clear()
    arrays.clear()


class Session:
    """Remembers the crops and the scores of the network, or of random numbers in its place."""

    def __init__(self, session):
        self.session, self.calls = session, []

    def scores(self, *shape):
        logits = rng.normal(0, 1, shape).astype(np.float32)
        for row in logits.reshape(-1, shape[-1]):
            row[rnd.choice([0, 0, 1, 2, 3, 4, rnd.randrange(shape[-1])])] += rnd.choice([0, 3, 9, 9, 9])
        return logits

    def run(self, names, inputs):
        crops = inputs["crops"]
        n = len(crops)
        logits = self.session.run(names, inputs) if self.session else [
            self.scores(n, 2, 11), self.scores(n, 7), self.scores(n, 3, 11)]
        self.calls.append([keep(np.round(crops[:, 0] * 255).astype(np.uint8)), *map(keep, logits)])
        return logits


real = N.NumberReader().session
N._reader = N.NumberReader.__new__(N.NumberReader)


def number(v):
    return None if v is None else float(v) if np.isfinite(v) else str(v)


def described(symbols):
    """The tokens and where the symbols are."""
    return [[str(s), None if s.coordinates is None else [number(v) for v in s.coordinates]] for s in symbols]


def answer(image, symbols, staff, session=None):
    """The crops and scores of each call of the network, and the symbols with the durations they remember."""
    N._reader.session = Session(session)
    result = N.read_numbers(image, symbols, staff)
    durations = [s._duration and [s._duration.fraction.numerator, s._duration.fraction.denominator] for s in result]
    return N._reader.session.calls, [[str(s), d] for s, d in zip(result, durations)]


def symbol(rhythm, x, position="upper"):
    pitch = rhythm.startswith("note")
    at = None if x is None else np.array([x, 60], np.float32)
    if pitch or rhythm.startswith("rest"):
        return EncodedSymbol(rhythm, "C4" if pitch else ".", "_", "staccato", "slurStart", position, at)
    return EncodedSymbol(rhythm, coordinates=at)


seen = Counter()


def count(before, after):
    after = [s for s, _ in after]
    seen.update(rests=sum(s.startswith("rest_") and s.split()[0].endswith("m") for s in after),
                whole=sum(s.startswith("measureRest") for s in after),
                numerators=sum(s.startswith("timeSignature") and s[13] != "/" for s in after),
                dropped=len(before) - len(after))


# The staffs of the recordings


def staff_of(recorded):
    staff = M.Staff([M.StaffPoint(p["x"], p["y"], p["angle"]) for p in recorded["grid"]])
    for s in recorded["symbols"]:
        if s["class"] == "BarLine":
            line = M.BarLine(RotatedBoundingBox(((0.0, 0.0), (1.0, 1.0), 0.0), None))
            line.center = tuple(s["center"])
            staff.add_symbol(line)
    staff.is_grandstaff = recorded["is_grandstaff"]
    return staff


out["recorded"], out["singles"] = [], []
for folder in sorted(recordings.glob("*/photo/1")):
    recorded = json.loads((folder / "staffImages.json").read_text())
    npz = np.load(folder / "staffImages.npz")
    page = folder.parent.parent.name
    for index, tokens in enumerate(recorded["tokens"]):
        def read(position=None):
            return [EncodedSymbol(*(t[k] for k in ("rhythm", "pitch", "lift", "articulation", "slur", "position")),
                                  t["coordinates"] and npz[t["coordinates"]["array"]])
                    for t in tokens if position is None or t["position"] != position]

        image = npz[recorded["image"][index]["array"]]
        staff = staff_of(recorded["staff"][index])
        calls, result = answer(image, read(), staff, real)
        assert [s for s, _ in result] == [str(EncodedSymbol(*(t[k] for k in (
            "rhythm", "pitch", "lift", "articulation", "slur", "position")))) for t in recorded["withNumbers"][index]]
        out["recorded"].append([page, index, calls])

        # One of the two staffs, with rests in place of the notes of some measures
        part = rnd.randrange(2)
        symbols = read(["lower", "upper"][part])
        for measure in N._measures(symbols):
            timed = [symbols[i] for i in measure if N._is_timed(symbols[i])]
            if rnd.random() < 0.5:
                continue
            kinds = [["rest_1"], ["rest_0m"], ["rest_2", "rest_2"], ["rest_8", "rest_4"], ["rest_1", "rest_2."]]
            for k, rhythm in enumerate(rnd.choice(kinds)):
                if k < len(timed):
                    timed[k].rhythm, timed[k].pitch = rhythm, "."
            for s in timed[2:]:
                s.rhythm = "chord"
        before = described(symbols)
        calls, result = answer(image, symbols, staff.split()[part], real)
        out["singles"].append([page, index, part, before, calls, result])
        count(before, result)
if out["recorded"]:
    print("recorded", len(out["recorded"]), "singles", dict(seen))
    write(core / "tests/data/private")

# Random staffs
seen = Counter()
out = {"random": []}
bars = ["barline"] * 5 + ["doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd", "repeatEndStart"]
notes = ["note_4", "note_2", "note_8G", "chord", "note_4", "rest_4", "rest_8G", "note_12", "note_4."]
rests = [["rest_1"], ["rest_1"], ["rest_0m"], ["rest_2m"], ["rest_2", "chord", "rest_4"], ["rest_4"],
         ["rest_4", "rest_4."], ["rest_1", "rest_1"], ["rest_16", "rest_0m", "rest_2"]]
for _ in range(400):
    unit, width, height = rnd.choice([6.0, 7.5, 8.0, 9.25, 12.0]), rnd.randrange(200, 420), rnd.randrange(110, 160)
    top = height / 2 - 2 * unit + rnd.uniform(-10, 10)
    if rnd.random() < 0.05:  # partly outside of the image
        top += rnd.choice([-1, 1]) * (height / 2 - 2 * unit)
    start, end = rnd.randrange(0, 30), width - rnd.randrange(1, 30)
    slope = rnd.choice([0, 0, 0.01])
    image = np.full((height, width), rnd.randrange(200, 256), np.uint8)
    for i in range(5):
        y = round(top + i * unit)
        image[max(y, 0):max(y + 1, 0), start:end] = rnd.randrange(0, 90)
    for _ in range(rnd.randrange(6)):
        x, y = rnd.randrange(width), rnd.randrange(height)
        image[y:y + rnd.randrange(30), x:x + rnd.randrange(14)] = rnd.randrange(256)
    if rnd.random() < 0.3:
        image = np.stack([image, np.clip(image, 20, 220), image // 2 + 60], axis=-1)
    # Measures, and where the segmentation saw their bar lines
    count_measures = rnd.randrange(1, 6)
    edges = np.linspace(start + 25, end - rnd.choice([0, 30]), count_measures + 1)
    bar_lines = [float(e) + rnd.uniform(-2, 2) for e in edges[1:] if rnd.random() < 0.9]
    if rnd.random() < 0.2:
        bar_lines.append(float(start) + rnd.uniform(0, 80))
    rnd.shuffle(bar_lines)
    place = lambda x: None if rnd.random() < 0.05 else np.nan if rnd.random() < 0.02 else round(x, 1)
    symbols = [symbol("clef_G2", place(start + 8.0)), symbol("keySignature_1", place(start + 14.0))]
    if rnd.random() < 0.8:
        symbols.append(symbol(f"timeSignature/{rnd.choice([1, 2, 4, 8, 16, 32])}", place(start + 20.0)))
    if rnd.random() < 0.15:
        symbols.append(symbol("repeatStart", place(start + 24.0)))
        if rnd.random() < 0.7:
            bar_lines.append(start + 24.0)
    for a, b in zip(edges, edges[1:]):
        rhythms = rnd.choice(rests) if rnd.random() < 0.6 else [rnd.choice(notes) for _ in range(rnd.randrange(1, 6))]
        if rnd.random() < 0.1:
            rhythms = ["clef_F4", "keySignature_-2", "timeSignature/2", *rhythms]
        x = a if rnd.random() < 0.8 else a - 60
        symbols += [symbol(r, place(x + (k + 1) * (b - a) / (len(rhythms) + 1))) for k, r in enumerate(rhythms)]
        if rnd.random() < 0.95:
            symbols.append(symbol(rnd.choice(bars), place(b)))
    grid = [(float(x), [top + i * unit + slope * x for i in range(5)]) for x in range(start, end, 25)]
    grand = rnd.random() < 0.1
    if grand:
        grid = [(x, y + [v + 10 * unit for v in y]) for x, y in grid]
    staff = M.Staff([M.StaffPoint(x, y, 0.0) for x, y in grid])
    staff.is_grandstaff = grand
    for x in bar_lines:
        staff.add_symbol(M.BarLine(RotatedBoundingBox(((x, top), (1.0, 4 * unit), 0.0), None)))
    before, given = described(symbols), image.copy()
    try:
        calls, result = answer(image, symbols, staff)
        count(before, result)
    except IndexError:
        calls, result = N._reader.session.calls, None
        seen["error"] += 1
    out["random"].append([keep(given), grand, grid, bar_lines, before, calls, result])
print("random", len(out["random"]), dict(seen))
write(core / "tests/data")
