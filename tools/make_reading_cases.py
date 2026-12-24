"""Makes crates/homr-core/tests/data/reading.json and .npz: what native homr answers between the staffs and the symbols
of the voices, for random input: the restored triplets, the voices of systems with hidden staffs, and staff images from
small pages with bent staffs. Run with a Python that has homr a48efea.

Usage: python tools/make_reading_cases.py [seed]"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import homr.model as M
import homr.staff_dewarping as D
import homr.staff_parsing as P
import homr.transformer.vocabulary as V
import homr.triplet_restoration as T
from homr.debug import Debug
from homr.staff_regions import StaffRegions
from homr.transformer.vocabulary import EncodedSymbol

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261224
core = Path(__file__).parent.parent / "crates/homr-core"
rng, rnd = np.random.default_rng(seed), random.Random(seed)
out, arrays, seen = {}, {}, Counter()
for module in (V, P, D):
    module.eprint = lambda *a: None


def keep(array):
    name = f"a{len(arrays)}"
    arrays[name] = np.ascontiguousarray(array)
    return {"array": name}


def text(symbols):
    """Rhythm, pitch and position; the other tokens go through these steps as they are."""
    assert all(s.lift == s.articulation == s.slur == "." for s in symbols)
    return ",".join(f"{s.rhythm} {s.pitch} {s.position}" for s in symbols)


def note(rhythm, position, pitch=None):
    pitch = pitch or (rnd.choice("CDEFGAB") + rnd.choice("345") if rhythm.startswith("note") else "_")
    return EncodedSymbol(rhythm, pitch, position=position)


def join(chords):
    result = []
    for chord in chords:
        for i, symbol in enumerate(chord):
            result += [EncodedSymbol("chord")] * (i > 0) + [symbol]
    return result


LENGTHS = {"2": 48, "4": 24, "8": 12, "16": 6, "32": 3, "4.": 36, "8.": 18, "2.": 72, "1": 96, "12": 8, "6": 16}


def measure(voices, triplets):
    """Each voice fills the measure on its own; the notes that start together become a chord, as it is printed. Some
    beats are triplets, given as plain notes."""
    length = rnd.choice([96, 72, 48])
    starts = {}
    for voice in voices:
        at = 0
        while length - at >= 3:
            left = length - at
            if rnd.random() < triplets and left >= 24:
                value, step = rnd.choice([("8", 8), ("8", 8), ("16", 4), ("4", 16)])
                if step * 3 <= left:
                    for _ in range(rnd.choice([1, 1, 2]) if step * 6 <= left else 1):
                        for _ in range(3):
                            kind = "rest" if rnd.random() < 0.15 else "note"
                            for _ in range(rnd.choice([1, 1, 2])):
                                starts.setdefault(at, []).append(note(f"{kind}_{value}", voice))
                            at += step
                    continue
            value = rnd.choice([v for v, n in LENGTHS.items() if n <= left])
            kind = "rest" if rnd.random() < 0.15 else "note"
            starts.setdefault(at, []).append(note(f"{kind}_{value}", voice))
            at += LENGTHS[value]
    chords = [starts[at] for at in sorted(starts)]
    for chord in chords:
        rnd.shuffle(chord)
        if rnd.random() < 0.03:
            chord.append(note(rnd.choice(["note_8G", "note_4", "rest_0"]), rnd.choice(voices)))
    if chords and rnd.random() < 0.1:
        chords.pop(rnd.randrange(len(chords)))
    return chords


# Triplets
out["triplets"] = []
for _ in range(380):
    voices = rnd.sample(["upper", "lower", "upper2", "lower2"], rnd.choice([1, 2, 2, 2, 3]))
    share = rnd.choice([0, 0.2, 0.5, 0.8])
    chords = []
    for _ in range(rnd.randrange(2, 12)):
        chords += measure(voices, share)
        if rnd.random() < 0.95:
            chords.append([EncodedSymbol(rnd.choice(["barline"] * 6 + ["repeatEnd", "newline", "rest_2m", "clef_G2"]))])
    symbols = join(chords)
    restored = T.restore_unmarked_triplets(symbols)
    changed = sum(a.rhythm != b.rhythm for a, b in zip(symbols, restored))
    seen.update(changed=changed > 0, notes=changed)
    out["triplets"].append([text(symbols), [i for i, (a, b) in enumerate(zip(symbols, restored)) if a.rhythm != b.rhythm],
                            text([b for a, b in zip(symbols, restored) if a.rhythm != b.rhythm])])
print("triplets", len(out["triplets"]), dict(seen))
seen = Counter()


# Voices
def flat_staff(x, y, unit=10.0, grand=False):
    ys = [y + unit * i for i in range(5)] + [y + 100 + unit * i for i in range(5 if grand else 0)]
    staff = M.Staff([M.StaffPoint(x + 20.0 * i, ys, 0.0) for i in range(3)])
    staff.is_grandstaff = grand
    return staff


def reading(grand):
    voices = ["upper", "lower"] if grand else ["upper"]
    chords = []
    signs = [[EncodedSymbol(f"clef_{rnd.choice(['G2', 'F4', 'C3'])}", "_", position=v) for v in voices],
             [EncodedSymbol(f"keySignature_{rnd.randrange(-3, 4)}")],
             [EncodedSymbol(f"timeSignature{rnd.choice(['3/4', '4/4', '/8'])}")]]
    for sign in signs:
        if rnd.random() < 0.8:
            chords.append(sign)
    if rnd.random() < 0.2:
        rnd.shuffle(chords)
    if rnd.random() < 0.2 and len(chords) > 1:
        chords = [chords[0] + chords[1], *chords[2:]]
    if rnd.random() < 0.1:
        chords.insert(rnd.randrange(len(chords) + 1), [EncodedSymbol(rnd.choice(["repeatStart", "barline"]))])
    for _ in range(rnd.choice([1, 1, 2])):
        chords += [[note("rest_2m", "upper")]] if rnd.random() < 0.1 else measure(voices, 0.1)
        if rnd.random() < 0.95:
            chords.append([EncodedSymbol(rnd.choice(["barline", "barline", "repeatEnd", "doublebarline"]))])
    if rnd.random() < 0.1:
        chords.insert(rnd.randrange(len(chords)), [note(rnd.choice(["clef_F4", "clef_G2"]), "lower", "_")])
    return join(chords)


out["voices"] = []
for _ in range(300):
    full = [rnd.random() < 0.4 for _ in range(rnd.randrange(1, 5))]
    layouts = []
    for _ in range(rnd.randrange(1, 5)):
        layout = [kind for kind in full if rnd.random() < 0.7] or full[:1]
        if rnd.random() < 0.1:
            layout[rnd.randrange(len(layout))] ^= True
        layouts.append(full if rnd.random() < 0.5 else layout)
    staffs, readings = [], {}
    for layout in layouts:
        row = [flat_staff(0.0, 300.0 * i, grand=grand) for i, grand in enumerate(layout)]
        for staff in row:
            readings[id(staff)] = [] if rnd.random() < 0.08 else reading(staff.is_grandstaff)
        staffs.append(M.MultiStaff(row, []))
    order = []

    def answer(debug, index, staff, *rest):
        order.append(id(staff))
        return readings[id(staff)]

    P.parse_staff_image = answer
    voices = P.parse_staffs(Debug(np.zeros((1, 1)), "", False), staffs, None, None)
    ids = [id(staff) for row in staffs for staff in row.staffs]
    out["voices"].append([layouts, [text(readings[i]) for i in ids], [ids.index(i) for i in order],
                          [text(voice) for voice in voices]])
    seen.update(hidden=len({len(row) for row in layouts}) > 1, apart=len(voices) < max(map(len, layouts)))
print("voices", len(out["voices"]), dict(seen))
seen = Counter()


# Staff images
def bent_page():
    """A page with one to three staffs that bend, and dark areas at some edges."""
    width, height = rnd.randrange(300, 900), rnd.randrange(160, 420)
    count = rnd.randrange(1, 4)
    page = np.full((height, width), rnd.randrange(170, 256), np.uint8)
    page[:, : rnd.randrange(1, width)] -= rnd.randrange(0, 20)
    unit = rnd.uniform(4, height / count / 9)
    staffs = []
    for i in range(count):
        middle = height * (i + 0.5) / count
        slope, bend, wave = rnd.uniform(-0.06, 0.06), rnd.uniform(0, 14), rnd.uniform(60, 400)
        start = rnd.randrange(0, 60)
        end = width - rnd.randrange(1, 60)
        if rnd.random() < 0.15:
            end = min(end, start + rnd.randrange(30, 200))
        line = lambda x: middle + slope * (x - width / 2) + bend * math.sin(x / wave)
        points = []
        for x in range(start, end):
            for k in range(5):
                y = round(line(x) + (k - 2) * unit)
                if 0 <= y < height:
                    page[y, x] = 30
            if (x - start) % 30 == 0:
                ys = [line(x) + (k - 2) * unit + rnd.uniform(-0.3, 0.3) for k in range(5)]
                points.append(M.StaffPoint(float(x), ys, 0.0))
        if rnd.random() < 0.2 and len(points) > 14:
            del points[5 : rnd.randrange(9, 13)]  # Where no points are near, the staff has no lines
        if rnd.random() < 0.08:  # Beside the page
            points = [M.StaffPoint(p.x, [y + height + 100 for y in p.y], 0.0) for p in points]
        staffs.append(M.Staff(points))
    for _ in range(rnd.randrange(8)):
        x, y = rnd.randrange(width), rnd.randrange(height)
        page[y : y + rnd.randrange(3, 30), x : x + rnd.randrange(3, 30)] = rnd.randrange(100)
    if rnd.random() < 0.5:
        page[:, : rnd.randrange(5, 60)] = rnd.randrange(80, 100)
    if rnd.random() < 0.5:
        page[height - rnd.randrange(2, 50) :, rnd.randrange(width) :] = rnd.randrange(60)
    return page, staffs


out["images"] = []

while len(out["images"]) < 30:
    page, staffs = bent_page()
    regions = StaffRegions([M.MultiStaff([staff], []) for staff in staffs])
    kept = keep(page)
    extents = []
    for staff in staffs:
        points = [[rnd.uniform(-20, 1300), rnd.uniform(-10, 266)] for _ in range(40)]
        grid = [[p.x, *p.y] for p in staff.grid]
        try:
            image, moved, to_page = P.prepare_staff_image(Debug(page, "", False), 0, staff, page.copy(), regions)
            straight = [[p.x, *p.y] for p in moved.grid]
            result = [keep(image), straight, moved.average_unit_size, [list(map(float, to_page(tuple(p)))) for p in points]]
        except Exception as e:  # noqa: BLE001
            seen[f"{type(e).__name__}: {str(e)[:60]}"] += 1
            result = None
        extents.append([grid, points, result])
    out["images"].append([kept, extents])
print("images", sum(len(e) for _, e in out["images"]), dict(seen))

data = core / "tests/data"
(data / "reading.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf8", newline="\n")
np.savez_compressed(data / "reading.npz", **arrays)
print((data / "reading.json").stat().st_size, (data / "reading.npz").stat().st_size)
