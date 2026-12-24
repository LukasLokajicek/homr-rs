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

import cv2
import numpy as np
import pypdfium2

from homr_recording import keep, read, web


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
    systems = staffs_of(read(f"scan{number + 1}", [scan]) / "1")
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


pages = {
    "quartet": stack([1, 2, 3, 4, 5, 6, 7, 0], [-25, -25, -25, 45] * 2, [(0, 3), (4, 7)]),
    "hidden": without_violin(),
    "rests": stack([1, 2, 3, 4, 5, 6], [30] * 6, [], put_rests),
}
for name, page in pages.items():
    keep(read(name, [page]) / "1", name)
