"""Makes crates/homr-core/src/transformer/vocabulary.txt and crates/homr-core/tests/data/types.json and .npz: what the
small parts of native homr that all steps share answer for random input. Run with a Python that has homr a48efea.

Usage: python tools/make_types_cases.py [seed] [times as many cases]"""
import json
import random
import sys
import threading
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

import homr.bounding_boxes as B
import homr.model as M
import homr.transformer.vocabulary as V
from homr.image_utils import crop_image_and_return_new_top
from homr.point_mapping import chain, undo_crop, undo_resize
from homr.transformer.utils import softmax

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261224
times = int(sys.argv[2]) if len(sys.argv) > 2 else 1
core = Path(__file__).parent.parent / "crates/homr-core"
rng, rnd = np.random.default_rng(seed), random.Random(seed)
out, arrays = {}, {}
V.eprint = lambda *a: None

# The vocabulary
vocabulary = V.Vocabulary()
branches = [getattr(vocabulary, b) for b in ("rhythm", "pitch", "lift", "articulation", "slur", "position")]
for branch in branches:
    assert list(branch.values()) == list(range(len(branch)))
if len(sys.argv) == 1:
    text = "".join(" ".join(branch) + "\n" for branch in branches)
    (core / "src/transformer/vocabulary.txt").write_text(text, encoding="utf8", newline="\n")
rhythms, pitches, lifts, articulations, slurs, positions = map(list, branches)

fraction = lambda f: [f.numerator, f.denominator]
tokens = str  # the six, with a space between


def duration(s):
    d = s.get_duration()
    return [*fraction(d.base_duration), d.dots, d.actual_notes, d.normal_notes, *fraction(d.fraction), d.kern]


out["rhythms"] = [
    [r, duration(V.EncodedSymbol(r)), V.EncodedSymbol(r).remove_tuplet().rhythm, V.EncodedSymbol(r).is_tuplet(),
     V.has_rhythm_symbol_a_position(r), V.is_beamable(V.EncodedSymbol(r)), V.octaves_of_clef(r), V.octaves_of_shift(r)]
    for r in [*rhythms, "measureRest", "newline", "rest_14m", "timeSignature3/4", "note_9.", "note_100", "rest_35"]]
out["slurs"] = [[s, *V.split_slur_and_beam(s)] for s in slurs]
out["pitches"] = [[p, o, V.transpose_octaves(p, o)] for p in pitches for o in (-1, 0, 1)]


def symbol(rhythm=None):
    rhythm = rhythm or rnd.choice(rhythms)
    if rnd.random() < 0.9 and not V.has_rhythm_symbol_a_position(rhythm):
        return V.EncodedSymbol(rhythm)
    return V.EncodedSymbol(rhythm, rnd.choice(pitches[-12:]), rnd.choice(lifts), rnd.choice(articulations),
        rnd.choice(slurs),
                           rnd.choice(positions))


out["symbols"] = []
for _ in range(400 * times):
    s = symbol()
    add_a = rnd.sample(["accent", "staccato", "dynamic_dolce", "trill"], rnd.randrange(3))
    add_s = rnd.sample(["slurStart", "slurStop", "beamStop"], rnd.randrange(3))
    away = rnd.sample(["accent", "staccato", "dynamic_dolce", "dynamic", "tenuto", "fermata", "_", "slurStart",
        "beamStop"], 4)
    a, s2, = s.strip_articulations(away)
    b, s3 = s.strip_slurs(away)
    out["symbols"].append([tokens(s), s.is_valid(), add_a, tokens(s.add_articulations(add_a)), add_s,
        tokens(s.add_slurs(add_s)),
                           away, a, tokens(s2), b, tokens(s3), tokens(s.to_upper_position()),
                           tokens(s.change_lift("N"))])

notes = [f"{kind}_{d}" for kind in ("note", "rest") for d in ("2", "4", "4.", "8", "6", "12", "12", "24", "8G", "0")]
common = [*notes, *notes, *["chord"] * 24, *["barline"] * 6, "repeatEnd", "clef_G2", "clef_F4", "clef_F4",
    "keySignature_1",
          "keySignature_2", "timeSignature/4", "timeSignature/8", "newline", "dynamic_f"]
out["sequences"] = []
for _ in range(200 * times):
    sequence = [symbol(rnd.choice(common)) for _ in range(rnd.randrange(45))]
    if rnd.random() < 0.7:  # few pitches, so that some are there twice
        for s in sequence:
            if s.rhythm.startswith(("note", "rest")):
                s.pitch, s.articulation, s.slur = rnd.choice(pitches[-3:]), "_", "_"
    out["sequences"].append([
        [tokens(s) for s in sequence],
        [tokens(s) for s in V.remove_duplicated_symbols(sequence, cleanup_tuplets=True)],
        [tokens(s) for s in V.remove_duplicated_symbols(sequence, cleanup_tuplets=False)],
        [[tokens(s) for s in c] for c in V.sort_token_chords(sequence)],
        [[tokens(s) for s in c] for c in V.sort_token_chords(sequence, keep_chord_symbol=True)]])

# Fractions
out["fractions"] = []
for _ in range(300 * times):
    a, b = (Fraction(rnd.randint(-60, 60), rnd.choice([1, 2, 3, 4, 7, 48, 64, -8])) for _ in range(2))
    some = [Fraction(rnd.randint(0, 40), rnd.choice([1, 2, 3, 8, 12])) for _ in range(rnd.randint(1, 7))]
    out["fractions"].append([fraction(a), fraction(b), *map(fraction, (a + b, a - b, a * b,
        a / b if b else Fraction(0), abs(a))),
                             a < b, round(a), int(a), str(a), float(a), [fraction(f) for f in some],
                             fraction(Fraction(np.median(some))), fraction(sum(some, Fraction(0)))])

# NumPy
lengths = [*range(1, 40), 127, 128, 129, 130, 135, 136, 255, 256, 257, 264, 1000, 4099]
values = [rng.normal(rng.uniform(-100, 100), 10.0 ** rng.integers(-3, 4), n) for n in lengths]
arrays["numpy/lengths"], arrays["numpy/values"] = np.array(lengths, np.int32), np.concatenate(values)
arrays["numpy/results"] = np.array([[np.sum(v), np.mean(v), np.std(v), np.median(v)] for v in values])
a, b = rng.uniform(-50, 50, 600), rng.uniform(-9, 9, 600)
a[::3], b[::3] = np.round(a[::3]) / 10, rng.choice([0.1, -0.1, 0.5, 2.0], 200)
arrays["numpy/floor_div"] = np.array([[x, y, float(x) // float(y)] for x, y in zip(a, b)])
logits = rng.normal(0, 8, (60, 285)).astype(np.float32)
arrays["numpy/logits"], arrays["numpy/softmax"] = logits, softmax(logits)

# Parts of images, and points mapped back
image = np.arange(35 * 23 * 3, dtype=np.uint8).reshape(35, 23, 3)
arrays["crop/image"] = image
out["crops"] = []
for _ in range(200):
    box = [float(v) for v in rng.uniform(-10, 45, 4)]
    if rnd.random() < 0.4:
        box = [round(v * 2) / 2 for v in box]
    part, at = crop_image_and_return_new_top(image, *box)
    out["crops"].append([box, [int(v) for v in at], part.shape[1], part.shape[0], part.ravel().tolist()[:60]])
mapping = chain(undo_crop(-3.5, 7), undo_resize((300, 200, 3), (128, 131)), undo_crop(11, 0.25))
out["mapped"] = [[p, mapping(p)] for p in [(float(x), float(y)) for x, y in rng.uniform(0, 500, (20, 2))]]

# Boxes
flat = lambda box: [float(v) for v in (*box[0], *box[1], box[2])]
out["boxes"], polygons = [], []


def described(b):
    """The box and the number of its polygon."""
    polygons.append(np.asarray(b.polygon, np.int32).reshape(-1, 2))
    return [flat(b.box), len(polygons) - 1]



def random_box(near=None):
    x, y = near if near else rng.uniform(0, 900, 2)
    x, y = x + rng.uniform(-60, 60), y + rng.uniform(-60, 60)
    size = rng.uniform(1, 120), rng.uniform(1, 12 if rnd.random() < 0.6 else 120)
    angle = rng.choice([rng.uniform(-8, 8), rng.uniform(-180, 180), 0, 45, 90])
    single = lambda values: tuple(np.float32(v).item() for v in values)
    return single((x, y)), single(size), float(np.float32(angle))


def answers(a, b):
    left, right = B.RotatedBoundingBox(a, None), B.RotatedBoundingBox(b, None)
    round_a, round_b = B.BoundingEllipse(a, None), B.BoundingEllipse(b, None)
    t, x, unit = rnd.randint(-3, 20), rnd.uniform(-100, 1000), rnd.uniform(5, 30)
    return [flat(a), flat(b), t, x, unit, described(left), described(round_a),
            [float(v) for p in (left.top_left, left.bottom_left, left.top_right, left.bottom_right) for v in p],
            described(left.make_box_thicker(t)), described(left.make_box_taller(t)),
                described(left.move_to_x_horizontal_by(t)),
            described(round_a.make_box_thicker(abs(t))), described(round_a.make_box_taller(t)),
            float(left.get_center_extrapolated(x)), bool(left.is_overlapping_extrapolated(right, unit)),
            left.is_overlapping(right), left.is_intersecting(right), left.is_overlapping(round_b),
                round_a.is_overlapping(round_b)]


for _ in range(250 * times):
    a = random_box()
    b = random_box(a[0])
    if rnd.random() < 0.3:  # another piece of the same line
        b = (a[0][0] + rnd.uniform(-150, 150), a[0][1] + rnd.uniform(-4, 4)), a[1], a[2]
    out["boxes"].append(answers(a, b))


def blobs(shape):
    noise = cv2.GaussianBlur(rng.random(shape).astype(np.float32), (0, 0), float(rng.choice([1.2, 2.0, 3.0])))
    return (noise > np.quantile(noise, rng.uniform(0.6, 0.92))).astype(np.uint8)


def in_a_new_process(f):
    """OpenCV has random numbers for each thread: a new thread starts with those of a new process."""
    result = []
    thread = threading.Thread(target=lambda: result.append(f()))
    thread.start()
    thread.join()
    return result[0]


found = lambda boxes: [[b.debug_id, len(b.contours), *described(b)] for b in boxes]
out["masks"] = []
for i in range(8 * times):
    mask = blobs((150, 200))
    arrays[f"masks/{i}"] = mask
    small, large = [int(v) for v in rng.integers(1, 5, 2)], [int(v) for v in rng.integers(20, 60, 2)]
    out["masks"].append([
        small, large,
        *(found(B.create_rotated_bounding_boxes(mask, skip_merging=skip, min_size=small,
            max_size=large)) for skip in (False, True)),
        *(found(in_a_new_process(lambda: B.create_bounding_ellipses(mask, skip_merging=skip, min_size=small,
            max_size=large)))
          for skip in (False, True)),
        found(B.create_rotated_bounding_boxes(mask))])

# Staffs
point = lambda p: [float(p.x), [float(y) for y in p.y], float(p.angle), float(p.average_unit_size)]


def staff_answer(s):
    return [[point(p) for p in s.grid], [float(v) for v in (s.min_x, s.max_x, s.min_y, s.max_y, s.average_unit_size)],
            s.is_grandstaff, [[float(v) for v in x.center] for x in s.symbols]]


def random_staff(top):
    unit, count = rng.uniform(8, 20), int(rng.integers(1, 12))
    start, step = int(rng.integers(0, 4)) * 5, rnd.choice([5, 5, 5, 2.5])
    lines = lambda: [float(v) for v in top + unit * np.arange(5) + rng.normal(0, 1, 5)]
    s = M.Staff([M.StaffPoint(start + i * step, lines(), rng.uniform(-3, 3)) for i in range(count)])
    for _ in range(rnd.randrange(5)):
        box = random_box((float(rng.uniform(0, 60)), float(rng.uniform(top, top + 300))))
        s.add_symbol(M.BarLine(B.RotatedBoundingBox(box,
            None)) if rnd.random() < 0.5 else M.Note(B.BoundingEllipse(box, None), 3, None, None))
    return s


out["staffs"] = []
while len(out["staffs"]) < 80 * times:
    a, b = random_staff(100.0), random_staff(260.0)
    try:
        merged = a.merge(b)
    except IndexError:
        merged = None  # no common x
    parts = merged and merged.split()
    probe = B.RotatedBoundingBox(random_box((float(rng.uniform(-20, 80)), float(rng.uniform(80, 420)))), None)
    of = merged or a
    at = of.get_at(probe.center[0])
    out["staffs"].append([
        *([[point(p) for p in s.grid], [[type(x).__name__, flat(x.box.box)] for x in s.symbols]] for s in (a, b)),
        merged and staff_answer(merged), parts and [staff_answer(p) for p in parts], flat(probe.box),
            at and float(at.x),
        at and at.find_position_in_unit_sizes(probe), bool(of.is_on_staff_zone(probe)),
            staff_answer(of.transform_coordinates(mapping))])

arrays["polygons/lengths"] = np.array([len(p) for p in polygons], np.int32)
arrays["polygons/points"] = np.concatenate(polygons)
data = core / "tests/data"
(data / "types.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf8", newline="\n")
np.savez_compressed(data / "types.npz", **arrays)
print({k: len(v) for k, v in out.items()}, (data / "types.json").stat().st_size, (data / "types.npz").stat().st_size)
print("boxes: extrapolated, overlapping, intersecting, with ellipse, ellipses:",
    np.array([b[-5:] for b in out["boxes"]]).mean(0))
print("merged staffs", sum(s[2] is not None for s in out["staffs"]), "ellipses", [len(m[5]) for m in out["masks"]],
      "tuplets removed", sum(s[1] != s[2] for s in out["sequences"]))
