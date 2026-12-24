"""Lets native homr read pages and keeps of its recording what tests need, for tools/make_other_pages.py and
tools/make_known_pieces.py. These are run as <script> <homr-web folder> <empty folder for the full recordings>."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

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


def read(name, pictures):
    """Lets homr read a piece. Returns the folder of its recording, with a folder for each page from 1 on."""
    (work / name).mkdir(parents=True)
    for i, picture in enumerate(pictures):
        cv2.imwrite(str(work / name / f"page{i + 1}.png"), picture)
    recording.OUT = work / name / "recording"
    recording.state.update(page=0, stages={}, recorders={})
    recording.run_homr.read(work / name, recording.OUT / "piece.musicxml")
    return recording.OUT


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
