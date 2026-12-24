"""Makes crates/homr-core/tests/data/homr_tests.json and homr_tests_shadow.npz: homr's own tests, as what they give homr's functions and what these
answer. homr's tests are run as they are; each call of a function that is ported too is written down. So whatever homr's
tests expect of an answer, homr-core meets it if its answer is the same. Tests of homr's inner functions are not here:
they are written in Rust beside those functions.

Needs a checkout of homr at a48efea, as the installed package has neither its tests nor its training code, which the
tests use to read tokens and MusicXML. Libraries that only training itself needs are replaced by empty ones. Run with a
Python that has homr a48efea.

Usage: python tools/make_homr_test_cases.py <homr checkout>"""
import importlib
import json
import sys
import types
import unittest
import xml.etree.ElementTree as ET
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from unittest.mock import MagicMock

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])

MODULES = ["accidentals", "beams", "multiple_rest_parser", "music_xml_generator", "music_xml_parser",
           "music_xml_round_trip", "octave_shifts", "relieur", "staff_parsing", "triplet_restoration", "vocabulary",
           "circle_of_fifths"]


class Empty(MetaPathFinder, Loader):
    """Stands for the libraries of the training."""

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("torch", "albumentations", "augraphy"):
            return ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        module = MagicMock(name=spec.name)
        module.__path__, module.__name__, module.__spec__ = [], spec.name, spec
        return module

    def exec_module(self, module):
        pass


class Mark:
    """As much of pytest as these tests use, so that it need not be there."""

    @staticmethod
    def parametrize(names, values):
        def keep(function):
            function.cases = [dict(zip([n.strip() for n in names.split(",")], v if "," in names else [v])) for v in values]
            return function
        return keep


sys.meta_path.append(Empty())
pytest = types.ModuleType("pytest")
pytest.mark, pytest.raises = Mark, unittest.TestCase().assertRaises
sys.modules["pytest"] = pytest

import numpy as np  # noqa: E402

import homr.circle_of_fifths as circle_of_fifths  # noqa: E402
import homr.music_xml_generator as generator  # noqa: E402
import homr.relieur as relieur  # noqa: E402
import homr.system_repair as system_repair  # noqa: E402
import homr.transformer.vocabulary as vocabulary  # noqa: E402
import homr.triplet_restoration as triplet_restoration  # noqa: E402

calls = {}
current = ""
depth = 0


def text(xml):
    return ET.tostring(xml, encoding="unicode")


def symbols(voice):
    return [[str(s), s.image_coordinates] for s in voice]


def staff(s):
    points = [[p.x, [float(y) for y in p.y]] for p in s.grid]
    return [points, bool(s.is_grandstaff)]


def systems(page):
    return [[bool(row.certain), [staff(s) for s in row.staffs]] for row in page]


def given_xml(args, voices, title, inherited=None):
    return [[bool(args.large_page), args.metronome, args.tempo], [symbols(v) for v in voices], title, inherited]


def given_pages(paths):
    return [Path(p).read_text(encoding="utf8") for p in paths]


# homr's functions: where they are, their name, what they are given and what they answer.
FUNCTIONS = [
    (generator, "generate_xml", given_xml, text),
    (relieur, "process_concat", given_pages, lambda answer: text(answer[0])),
    (triplet_restoration, "restore_unmarked_triplets", symbols, symbols),
    (vocabulary, "remove_duplicated_symbols", lambda s, cleanup_tuplets=True: [symbols(s), cleanup_tuplets], symbols),
    (circle_of_fifths, "strip_naturals", symbols, symbols),
    (system_repair, "_ensure_same_number_of_staffs", systems, systems),
]


def recorded(name, function, given, answered):
    def call(*args, **kwargs):
        global depth
        # Only what a test calls, not what homr's functions call of each other.
        if not current or depth:
            return function(*args, **kwargs)
        before = given(*args, **kwargs)
        depth += 1
        try:
            answer = function(*args, **kwargs)
        except Exception:
            calls.setdefault(name.strip("_"), []).append([current, before, None])
            raise
        finally:
            depth -= 1
        calls.setdefault(name.strip("_"), []).append([current, before, answered(answer)])
        return answer
    return call


for module, name, given, answered in FUNCTIONS:
    setattr(module, name, recorded(name, getattr(module, name), given, answered))


def tests_of(module):
    """Each test with its name."""
    for name, item in vars(module).items():
        if isinstance(item, type) and issubclass(item, unittest.TestCase):
            for method in unittest.TestLoader().getTestCaseNames(item):
                yield method, item(method).debug
        elif name.startswith("test_"):
            for i, case in enumerate(getattr(item, "cases", [{}])):
                yield f"{name} {i}" if case else name, lambda item=item, case=case: item(**case)


count = 0
for name in MODULES:
    module = importlib.import_module(f"tests.test_{name}")
    for test, run in tests_of(module):
        current = f"{name}: {test}"
        run()  # Fails if homr does not pass its own test.
        current = ""
        count += 1

# The picture of one test has NumPy's random noise.
import tests.test_autocrop as autocrop_tests  # noqa: E402

shadow = {}


def autocrop_with_offset(photo):
    cropped, at = autocrop(photo)
    shadow.update(photo=photo, at=np.array(at, np.int64), size=np.array(cropped.shape[1::-1], np.int64))
    return cropped, at


autocrop, autocrop_tests.autocrop_with_offset = autocrop_tests.autocrop_with_offset, autocrop_with_offset
autocrop_tests.TestAutocrop("test_keeps_ink_in_shadow_beside_desk").debug()

path = Path(__file__).parent.parent / "crates/homr-core/tests/data/homr_tests.json"
path.write_text(json.dumps(calls, ensure_ascii=False, separators=(",", ":")), encoding="utf8", newline="\n")
np.savez_compressed(path.with_name("homr_tests_shadow.npz"), **shadow)
print(count, "tests;", {name: len(c) for name, c in calls.items()}, path.stat().st_size, "bytes")
