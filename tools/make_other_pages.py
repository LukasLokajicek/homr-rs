"""Makes crates/homr-core/tests/data/pages: small pages that are not piano music, and what native homr reads on them.
They are put together from the staffs of a scan in the public domain, which homr-web's repository has (see SOURCE.md
there and in the data):

  quartet  two systems of four staffs
  hidden   violin and piano, with the violin left out of one system
  rests    single staffs with rests of several measures, and gaps which homr's network for pieces of staffs is asked about

Of homr-web's recordings (reference/record_stages.py) only what the test needs is kept: the picture, the answers of the
networks and the MusicXML. Run with a Python that has homr a48efea, its models and pypdfium2. It takes some minutes.

Usage: python tools/make_other_pages.py <homr-web folder> <empty folder for the full recordings>"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2

web, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
data = Path(__file__).resolve().parent.parent / "crates/homr-core/tests/data/pages"
sys.dont_write_bytecode = True
sys.path.insert(0, str(web / "reference"))
sys.argv = ["record_stages.py", "", "", str(work)]
import record_stages as recording  # noqa: E402

import homr.number_recognition as numbers  # noqa: E402


class Session:
    """The number network, which record_stages.py does not record."""

    def __init__(self, session):
        self.session = session

    def run(self, names, inputs):
        scores = self.session.run(names, inputs)
        crops = np.round(inputs["crops"][:, 0] * 255).astype(np.uint8)
        # As one value, or a single call would look like a list of them.
        recording.record("numbers", calls={"call": [crops, *scores]})
        return scores


make_reader = numbers.NumberReader.__init__


def make_recorded_reader(self, *args, **kwargs):
    make_reader(self, *args, **kwargs)
    self.session = Session(self.session)


numbers.NumberReader.__init__ = make_recorded_reader
recording.install()


def read(name, picture):
    """Lets homr read a page. Returns the folder of its recording."""
    (work / name).mkdir(parents=True)
    cv2.imwrite(str(work / name / "page.png"), picture)
    recording.OUT = work / name / "recording"
    recording.state.update(page=0, stages={}, recorders={})
    recording.run_homr.read(work / name, recording.OUT / "piece.musicxml")
    return recording.OUT / "1"


def staffs_of(folder):
    """The staffs of a page, by systems, in pixels of its picture: left, right, top, bottom, unit size, grand staff."""
    prepared, arrays = json.loads((folder / "prepare.json").read_text()), np.load(folder / "prepare.npz")
    width = {name: arrays[prepared[name]["array"]].shape[1] for name in ("resized", "autocrop")}
    scale, (x, y) = width["resized"] / width["autocrop"], prepared["topLeft"]
    systems = json.loads((folder / "repaired.json").read_text())["multiStaffs"]
    return [[(s["min_x"] / scale + x, s["max_x"] / scale + x, s["min_y"] / scale + y, s["max_y"] / scale + y,
              s["average_unit_size"] / scale, s["is_grandstaff"]) for s in system["staffs"]] for system in systems]


# The violin's staffs of the first two pages, each as a strip: its picture, unit size, top line, start of the lines
document = pypdfium2.PdfDocument(str(web / "corpus/real/rieding-op35/score.pdf"))
scans, strips = [], []
for number in range(2):
    scan = cv2.cvtColor(np.array(document[number].render(scale=150 / 72).to_pil().convert("RGB")), cv2.COLOR_RGB2BGR)
    systems = staffs_of(read(f"scan{number + 1}", scan))
    scans.append((scan, systems))
    for left, right, top, bottom, unit, is_grand in [staff for system in systems for staff in system]:
        if not is_grand:
            start = max(0, int(left - 3 * unit))
            strip = scan[int(top - 4.5 * unit):int(bottom + 4.5 * unit), start:int(right + 3 * unit)]
            strips.append((strip, unit, int(4.5 * unit), int(left) - start))
document.close()

WIDTH = 1200


def stack(order, gaps, systems, edit=None):
    """A page of strips below each other, with a line and a bracket at the start of each system."""
    page = np.full((sum(strips[k][0].shape[0] + gap for k, gap in zip(order, gaps)) + 200, WIDTH + 60, 3), 255, np.uint8)
    top, staffs = 60, []
    for i, (k, gap) in enumerate(zip(order, gaps)):
        picture, unit, line, start = strips[k]
        picture = picture.copy()
        if edit:
            edit(i, picture, unit, line)
        height, width = picture.shape[0], min(picture.shape[1], WIDTH)
        place = page[top:top + height, 40:40 + width]
        np.minimum(place, picture[:, :width], out=place)
        staffs.append((top + line, top + height - line, 40 + start))
        top += height + gap
    for first, last in systems:
        x = min(staff[2] for staff in staffs[first:last + 1])
        cv2.line(page, (x, staffs[first][0]), (x, staffs[last][1]), (0, 0, 0), 2)
        cv2.rectangle(page, (x - 13, staffs[first][0] - 5), (x - 8, staffs[last][1] + 5), (0, 0, 0), -1)
    return page


def put_rests(i, picture, unit, line):
    """Puts rests of several measures with their numbers in place of some music."""
    lines, width = [int(round(line + k * unit)) for k in range(5)], picture.shape[1]
    rests = [[(0.2, 0.45, "12")], [(0.3, 0.5, "7"), (0.5, 0.72, "24")], [(0.75, 0.97, "3")]][i % 3]
    for left, right, number in rests:
        left, right = int(width * left), int(width * right)
        picture[:, left:right] = 255
        for y in lines:
            picture[y:y + 1, left:right] = 0
        for x in (left, right):
            picture[lines[0]:lines[4] + 1, x - 1:x + 1] = 0
        start, end = left + int(3 * unit), right - int(3 * unit)
        picture[lines[1] + int(unit / 2):lines[3] - int(unit / 2) + 1, start:end] = 0
        for x in (start, end):
            picture[lines[1]:lines[3] + 1, x - 1:x + 1] = 0
        font, size = cv2.FONT_HERSHEY_COMPLEX, unit / 11
        text_width = cv2.getTextSize(number, font, size, 2)[0][0]
        at = ((left + right - text_width) // 2, lines[0] - int(0.8 * unit))
        cv2.putText(picture, number, at, font, size, (0, 0, 0), 2, cv2.LINE_AA)


def without_violin():
    """The second page without the violin in its third system."""
    scan, systems = scans[1]
    _, _, top, bottom, unit, is_grand = systems[2][0]
    assert not is_grand
    page = scan.copy()
    page[int(top - 3.5 * unit):int(bottom + 3.5 * unit)] = 255
    return page


def keep(folder, name):
    """Copies what the test needs of a recording."""
    wanted = {"prepare": ["input"], "groups": ["probabilities"], "staffImages": ["encoderInput", "decoded"],
              "pageXml": ["xml"], "numbers": ["calls"]}
    masks = ["stems_rests", "notehead", "clefs_keys", "staff", "symbols"]
    (data / name).mkdir(parents=True, exist_ok=True)
    for stage in ["segmentation", *wanted]:
        if stage == "numbers" and not (folder / "numbers.json").exists():
            values, arrays = {"calls": []}, {}
        else:
            values, arrays = json.loads((folder / f"{stage}.json").read_text()), np.load(folder / f"{stage}.npz")
        if stage == "segmentation":
            values = {"result": {mask: values["result"][mask] for mask in masks}}
        else:
            values = {field: values[field] for field in wanted[stage]}
        if stage in ("groups", "numbers"):
            # A list also when there was one call only
            field = wanted[stage][0]
            values = {field: values[field] if isinstance(values[field], list) else [values[field]]}
        if stage == "numbers":
            values = {"calls": [call["call"] for call in values["calls"]]}
        used = {}

        def collect(value):
            if isinstance(value, dict) and "array" in value:
                name = value["array"]
                used[name] = arrays[name]
            elif isinstance(value, (dict, list)):
                for v in value.values() if isinstance(value, dict) else value:
                    collect(v)

        collect(values)
        text = json.dumps(values, separators=(",", ":"))
        (data / name / f"{stage}.json").write_text(text, encoding="utf8", newline="\n")
        np.savez_compressed(data / name / f"{stage}.npz", **used)
    print(name, sum(f.stat().st_size for f in (data / name).iterdir()), "bytes")


pages = {
    "quartet": stack([1, 2, 3, 4, 5, 6, 7, 0], [-25, -25, -25, 45] * 2, [(0, 3), (4, 7)]),
    "hidden": without_violin(),
    "rests": stack([1, 2, 3, 4, 5, 6], [30] * 6, [], put_rests),
}
for name, page in pages.items():
    keep(read(name, page), name)
