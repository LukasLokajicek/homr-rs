"""Reads recorded photos with js/read.mjs, from the pixels native homr had, and compares the MusicXML with native homr's.

Run with a Python that has cv2 and NumPy:
    check_whole_pages.py <recordings> <folder with native homr's MusicXML> <photo name>...
"""
import difflib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

READ = Path(__file__).resolve().parent.parent / "js" / "read.mjs"


def lines(text: str, comments: bool) -> list[str]:
    """One element a line, without the declaration; the comments hold the places of the symbols on the photo."""
    text = re.sub(r"^<\?xml.*?\?>\s*", "", text)
    if not comments:
        text = re.sub(r"<!--.*?-->", "", text)
    return text.replace("><", ">\n<").split("\n")


def main() -> None:
    recordings, native, photos = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    other = 0
    for name in photos:
        with tempfile.TemporaryDirectory() as folder:
            picture, out = Path(folder) / f"{name}.png", Path(folder) / f"{name}.musicxml"
            # The input is the first array of the stage. PNG keeps every pixel, unlike the JPEG decoders, which differ.
            pixels = np.load(recordings / name / "photo/1/prepare.npz")["a0"]
            cv2.imwrite(str(picture), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            command = ["node", str(READ), str(picture), "-o", str(out), "--no-straighten", "--timings"]
            subprocess.run(command, check=True)
            actual = out.read_text(encoding="utf-8")
        expected = (native / f"{name}.musicxml").read_text(encoding="utf-8")
        notes = expected.count("<note>") + expected.count("<note ")
        if lines(actual, True) == lines(expected, True):
            print(f"{name}: the same document, {notes} notes")
        elif lines(actual, False) == lines(expected, False):
            print(f"{name}: the same music, {notes} notes; the places of symbols differ")
        else:
            other += 1
            print(f"{name}: OTHER MUSIC than native homr's {notes} notes")
            print("\n".join(difflib.unified_diff(lines(expected, False), lines(actual, False), "native", "homr-rs", n=2)))
    sys.exit(bool(other))


main()
