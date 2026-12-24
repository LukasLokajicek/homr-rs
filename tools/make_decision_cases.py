"""Makes crates/homr-core/tests/data/decisions.json: what native homr decides where it is close. Small pages for
system_repair.py, with gaps exactly at the limit of 0.8 of the usual one; pairs of staffs for staff_relations.py with
equal probabilities, exactly 0.5 and NaN; and the loop of the decoder with odd answers of its network, up to its limit
of 608 symbols. Run with a Python that has homr a48efea; the models are not used.

Usage: python tools/make_decision_cases.py"""
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

import homr.model as M
import homr.staff_parsing as P
import homr.staff_relations as R
import homr.system_repair as S
import homr.transformer.decoder_inference as D
from homr.transformer.configs import Config

rnd = random.Random(20261224)
out = {}
R.eprint = S.eprint = P.eprint = lambda *a: None


# A staff as numbers, so that the test makes the same: x of the first point, number of the points, unit size, y of the
# top line, and for a grand staff y of the lower staff's top line. The points are 5 pixels apart.
def staff_of(spec):
    x, count, unit, *tops = spec
    single = [M.Staff([M.StaffPoint(x + 5.0 * k, [top + i * unit for i in range(5)], 0.0) for k in range(count)])
              for top in tops]
    return single[0].merge(single[1]) if len(single) == 2 else single[0]


def systems(rows):
    return [[row.certain, [[s.is_grandstaff, len(s.grid), float(s.min_x), float(s.min_y), float(s.max_y)]
                           for s in row.staffs]] for row in rows]


def answer(decide):
    """The systems, or None where homr fails because it can't merge two staffs."""
    try:
        return systems(decide())
    except ValueError as e:
        assert "merge" in str(e), e
        return None


# The repair of systems

seen = Counter()
out["repairs"] = []


def add_repair(page, same=1.0):
    """Pages which stay the same are only kept with that probability."""
    rows = [M.MultiStaff([staff_of(s) for s in specs], [], certain) for certain, specs in page]
    before = systems(rows)
    after = answer(lambda: S._ensure_same_number_of_staffs(rows))
    kind = "failed" if after is None else "same" if after == before else "changed"
    if kind == "same" and rnd.random() >= same:
        return
    seen[kind] += 1
    out["repairs"].append([page, after])


# Grand staffs (G), the two staffs of one which were not grouped (P) and single ones (s), in all orders. Within a pair
# there are 50 pixels, and 62.5 to the next: 50 is 0.8 of it. A little more or less must be decided otherwise.
for n in range(1, 5):
    for kinds in itertools.product("GPs", repeat=n):
        for wide in (62.5, 62.6, 62.4):
            top, page = 50.0, []
            for kind in kinds:
                if kind == "G":
                    page.append([False, [[0.0, 4, 10.0, top, top + 90]]])
                else:
                    page += [[False, [[0.0, 4, 10.0, y]]] for y in ([top] if kind == "s" else [top, top + 90])]
                top = round(top + (40 if kind == "s" else 130) + wide, 2)
            add_repair(page)
print("repairs at the limit", dict(seen))
seen.clear()

# Pages of one to six systems with any layouts, some of them certain and some staffs which can't be merged
layouts = ["".join(p) for n in (1, 2, 3) for p in itertools.product("sG", repeat=n)]
for _ in range(3000):
    usual, page, top = rnd.choice(layouts), [], 50.0
    inner = rnd.choice([5, 7])
    between, odd = inner * rnd.choice([1, 1.2, 1.25, 1.3, 2]), rnd.random() < 0.05
    sure = rnd.choice([0, 0.6])
    for _ in range(rnd.randrange(1, 7)):
        specs = []
        for kind in usual if rnd.random() < 0.6 else rnd.choice(layouts):
            place = [rnd.choice([0.0, 0.4, 5.0, 300.0]), rnd.choice([3, 4])] if odd else [0.0, 4]
            specs.append([*place, 10.0, round(top, 2)])
            top += 40 + inner * 10
            if kind == "G":
                specs[-1].append(round(top, 2))
                top += 40 + inner * 10
        top += (between - inner) * 10
        page.append([len(specs) > 1 and rnd.random() < sure, specs])
    add_repair(page, 0.1)
print("other repairs", dict(seen))

# The grouping of staffs: probabilities of no relation, of a grand staff and of the same system

seen.clear()
probabilities = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0, 0.5), (0.1, 0.45, 0.45), (0.1, 0.9, 0),
                 (0.1, 0, 0.9), (0.4, 0.3, 0.3), (0.49, 0, 0.51), (0.09, 0, 0.91), (0.2, 0.4, 0.4), (0.11, 0.89, 0),
                 (1 / 3, 1 / 3, 1 / 3), (float("nan"),) * 3]
out["groupings"] = []
for i in range(800):
    odd = i % 3 > 0
    specs, top = [], 20.0
    for _ in range(rnd.randrange(2, 8)):
        x, count = (rnd.choice([0.0, 0.0, 0.0, 5.0, 200.0, 2.5]), rnd.choice([4, 8, 40])) if odd else (0.0, 4)
        specs.append([x, count, rnd.choice([10.0, 10.0, 9.0]), top])
        top += rnd.choice([60.0, 90.0, 70.0 if i % 5 else 0.0])
    if rnd.random() < 0.2:
        rnd.shuffle(specs)
    staffs = [staff_of(s) for s in specs]
    pairs = R.vertical_pairs(staffs)
    chosen = [rnd.choice(probabilities) for _ in pairs]
    rows = answer(lambda: R.group_staffs(staffs, pairs, np.array(chosen, np.float32).reshape(-1, 3)))
    seen.update(failed=rows is None, nan=any(np.isnan(p[0]) for p in chosen),
                grand=sum(s[0] for _, row in rows or [] for s in row), several=sum(len(row) > 1 for _, row in rows or []))
    out["groupings"].append([specs, [[str(v) if np.isnan(v) else v for v in p] for p in chosen], rows])
print("groupings", dict(seen))

# The decoder's loop. Its network gives the scores of the tokens in this order, then the attention and the cache.

config = Config()
vocabularies = [config.rhythm_vocab, config.pitch_vocab, config.lift_vocab, config.articulation_vocab,
                config.slur_vocab, config.position_vocab]
sizes = [len(v) for v in vocabularies]
NAN = -1


class Output:
    def __init__(self, array):
        self.array = array

    def numpy(self):
        return self.array


class Decoder:
    """Answers with the best tokens of each step, or with NaN only. The last step is repeated."""

    def __init__(self, steps):
        self.steps, self.inputs, self.given = steps, {}, []

    def io_binding(self):
        return self

    def bind_cpu_input(self, name, value):
        self.inputs[name] = value

    def bind_ortvalue_input(self, *_):
        pass

    def bind_output(self, *_):
        pass

    def run_with_iobinding(self, iobinding):
        names = ("cache_len", "rhythms", "pitchs", "lifts", "articulations", "slurs")
        self.given.append([int(np.ravel(self.inputs[name])[0]) for name in names])

    def get_outputs(self):
        step = self.steps[min(self.given[-1][0], len(self.steps) - 1)]
        # The position comes before the articulation and the slur.
        scores = [np.full(sizes[k], np.nan) if step[k] == NAN else np.arange(sizes[k]) == step[k]
                  for k in (0, 1, 2, 5, 3, 4)]
        outputs = [Output(s.astype(np.float32)[None, None]) for s in scores]
        return [*outputs, Output(np.array([3, 4], np.float32)), *[None] * 32]


def random_step():
    return [rnd.randrange(3, sizes[0]), *(rnd.randrange(size) for size in sizes[1:])]


PAD, BOS, EOS = 0, 1, 2
ends = {"end": [EOS, 0, 0, 0, 0, 0], "end with other tokens": None, "no end": [], "PAD": [PAD, 0, 0, 0, 0, 0],
        "BOS": [BOS, 0, 0, 0, 0, 0], "NaN": [NAN] * 6, "NaN rhythm": [NAN, 1, 1, 1, 1, 1],
        "NaN pitch": [5, NAN, 1, 1, 1, 1], "NaN position": [5, 1, 1, 1, 1, NAN]}
out["decodings"] = []
for name, end in ends.items():
    for count in [0, 1, 2, 7] + ([607, 608, 609] if name == "end" else []):
        steps = [random_step() for _ in range(count if count < 600 else 1)]
        if count > 600:
            steps *= count
        last = [EOS, *random_step()[1:]] if end is None else end
        steps += [last] if last else []
        if not steps:
            continue
        network = Decoder(steps)
        decoder = D.ScoreDecoder(network, False, False, config)
        symbols = list(decoder.generate(np.array([[BOS]]), np.array([[0]]), context=np.zeros((1, 4, 4), np.float32)))
        texts = [str(s) for s in symbols]
        assert all(t == texts[-1] for t in texts[9:])
        # Long ones repeat a step: how often, and the step.
        short = [[count, steps[0]], [1, steps[-1]]] if count > 600 else [[1, s] for s in steps]
        out["decodings"].append([name, short, len(symbols), texts[:9], network.given[:9], network.given[-1]])
print("decodings", Counter(d[2] for d in out["decodings"]).most_common(4))

path = Path(__file__).parent.parent / "crates/homr-core/tests/data/decisions.json"
path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf8", newline="\n")
print(path.stat().st_size, "bytes", {name: len(cases) for name, cases in out.items()})
