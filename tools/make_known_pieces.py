"""Makes the pieces in crates/homr-core/tests/data/pages whose right notes are known: homr-web's generated test pieces,
read by native homr from pictures of their clean PDFs; pictures of the "scans" are ten times as large. Each page is kept
as tools/make_other_pages.py keeps its pages, and the right notes as answer.musicxml. homr reads these three without a
mistake, but not ode-violin-piano as pypdfium2 draws it; tests/known_pieces.rs checks that. Run with a Python that has
homr a48efea, its models and pypdfium2. It takes about two minutes.

Usage: python tools/make_known_pieces.py <homr-web folder> <empty folder for the full recordings>"""
import shutil
import sys

import cv2
import numpy as np
import pypdfium2

from homr_recording import data, keep, read, web

PIECES = ["two-pages", "triplets", "two-voices"]

for name in PIECES:
    folder = web / "corpus/pieces" / name
    document = pypdfium2.PdfDocument(str(folder / "score.pdf"))
    pictures = [cv2.cvtColor(np.array(page.render(scale=150 / 72).to_pil().convert("RGB")), cv2.COLOR_RGB2BGR)
                for page in document]
    document.close()
    recording = read(name, pictures)
    for number in range(1, len(pictures) + 1):
        keep(recording / str(number), f"{name}/{number}")
    shutil.copy(folder / "answer.musicxml", data / name / "answer.musicxml")
    (data / name / "homr.musicxml").write_bytes((recording / "piece.musicxml").read_bytes())
