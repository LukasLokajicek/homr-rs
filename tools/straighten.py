"""Page straightening in Python with OpenCV: the reference for crates/homr-core/src/straighten.rs. Not part of homr.

usage: python tools/straighten.py photos <folder> [out]   prints the decision and corners for each photo, and writes
                                                          overlays and straightened pages to <out>
       python tools/straighten.py compare <folder> <out> [part]
                                                          straightens the photos in Rust, writes them to <out> and
                                                          compares them with Python; part 0 to 3 takes every fourth
       python tools/straighten.py cases <recordings>      makes crates/homr-core/tests/data/straighten.npz, and
                                                          private/straighten.npz there of the recorded photos
       python tools/straighten.py shadows <folder>        throws made-up shadows on the photos and counts how often
                                                          staffs are cut off, with and without the check for them

Needs opencv-python 5.1.0, Pillow 13.0.0 and NumPy."""
import collections
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPOSITORY = Path(__file__).resolve().parent.parent
REASONS = ["too small", "no paper edges", "staffs beyond the edges"]
SMALL = 800  # the paper is looked for in a picture of this width
WIDTH = 1920  # homr reads pages at this width
SPARE = 1.25  # how much larger than the straightened page the sheet is when it is warped


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def shrink(photo):
    h, w = photo.shape[:2]
    return cv2.resize(photo, (SMALL, max(1, round(h * SMALL / w))), interpolation=cv2.INTER_AREA)


def paper_corners(small):
    """The four corners of the sheet (top left, top right, bottom right, bottom left), or None.

    The paper is whatever can be reached from the middle of the picture without crossing a sharp edge, once the
    printed music has been closed over."""
    h, w = small.shape[:2]
    blank = cv2.medianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, ellipse(17)), 7)
    edges = np.zeros((h, w), np.uint8)
    for channel in cv2.split(blank):
        edges |= cv2.Canny(channel, 15, 45)
    free = np.where(cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0, 0, 255).astype(np.uint8)
    _, labels = cv2.connectedComponents(free, connectivity=4)
    counts = np.bincount(labels[h // 4:3 * h // 4, w // 4:3 * w // 4].ravel(), minlength=2)[1:]
    if counts.max() == 0:
        return None
    paper = cv2.morphologyEx(np.where(labels == counts.argmax() + 1, 255, 0).astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    if not 0.3 * w * h < cv2.contourArea(hull) < 0.97 * w * h:
        return None
    for step in range(18):
        quad = cv2.approxPolyDP(hull, (0.01 + 0.005 * step) * cv2.arcLength(hull, True), True)
        if len(quad) == 4:
            q = quad.reshape(4, 2).astype(np.float64)
            s, d = q.sum(axis=1), q[:, 0] - q[:, 1]
            q = q[[s.argmin(), d.argmax(), s.argmax(), d.argmin()]]
            top, right, bottom, left = side_lengths(q)
            # Opposite sides of a photographed sheet are of similar length.
            if min(top, bottom) < 0.8 * max(top, bottom) or min(left, right) < 0.8 * max(left, right):
                return None
            return q
    return None


def side_lengths(q):
    d = np.roll(q, -1, axis=0) - q
    return np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)


def loses_staffs(small, q):
    """Whether a staff crosses the edges found or lies beyond them. The edge of a sheet runs through its blank
    margin, so such an edge is something else, mostly that of a shadow.

    A staff is a long and thick piece of connected ink. What is found on a dark ground is not ink on this paper."""
    h, w = small.shape[:2]
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ground = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, ellipse(17))
    # How far each pixel is inside the nearest edge; negative beyond it.
    ys, xs = np.mgrid[:h, :w].astype(np.float64)
    depth = np.full((h, w), np.inf)
    for (ax, ay), (bx, by), length in zip(q, np.roll(q, -1, axis=0), side_lengths(q)):
        depth = np.minimum(depth, ((ys - ay) * (bx - ax) - (xs - ax) * (by - ay)) / length)
    brightness = np.sort(ground[depth >= 0])
    if len(brightness) == 0:
        return True
    paper = int(brightness[len(brightness) // 2])
    ink = (grey.astype(int) * 10 < ground.astype(int) * 9) & (ground.astype(int) * 2 > paper)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    page = max(side_lengths(q)[[0, 2]])
    for i, (x, y, width, height, _) in list(enumerate(stats))[1:]:
        if max(width, height) * 3 < page:
            continue
        box = slice(y, y + height), slice(x, x + width)
        d = depth[box][labels[box] == i]
        if d.min() < -page / 200 and d.max() - d.min() > page / 20:
            return True
    return False


def between_centers(sx, sy):
    """Takes the middle of a pixel to where it is in an image `sx` and `sy` times as large."""
    return np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]])


def flatten(photo, q):
    """The sheet in grey, seen from straight above and not wider than pages are read, and the matrix from it to the
    photo."""
    top, right, bottom, left = side_lengths(q)
    width = int(max(top, bottom))
    # The side lengths in the photo are foreshortened by the tilt, so take the proportions of an A4 sheet.
    height = int(width * 2 ** 0.5) if left + right > top + bottom else int(width / 2 ** 0.5)
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(q.astype(np.float32), target)
    back = np.linalg.inv(matrix)
    new_width, new_height = (WIDTH, round(height * (WIDTH / width))) if width > WIDTH else (width, height)
    # From pixels of the straightened page to those it would have at the size it has in the photo.
    sx, sy = width / new_width, height / new_height
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    if SPARE / sx < 1:
        size = [round(v * (SPARE / sx)) for v in grey.shape[::-1]]
        grey = np.asarray(Image.fromarray(grey).resize(size, Image.BICUBIC))
    rx, ry = grey.shape[1] / photo.shape[1], grey.shape[0] / photo.shape[0]
    flat = cv2.warpPerspective(grey, between_centers(rx, ry) @ back @ between_centers(sx, sy), (new_width, new_height),
                               flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    return flat, back @ np.diag([sx, sy, 1])


def clean(grey):
    """Removes shadows: divides by the brightness of the paper, then stretches the contrast."""
    h, w = grey.shape
    # The brightness changes slowly: half the size shows it as well, for a fraction of the time.
    small = cv2.resize(grey, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    paper = cv2.medianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, ellipse(13)), 7)
    paper = cv2.resize(cv2.GaussianBlur(paper, (0, 0), 2.5), (w, h), interpolation=cv2.INTER_LINEAR)
    flat = cv2.divide(grey, paper, scale=255)
    return np.clip((flat.astype(np.float32) - 30) * 255 / 215, 0, 255).astype(np.uint8)


def find(photo):
    """The corners in the photo, or why it is left alone."""
    if photo.shape[1] < SMALL:
        return "too small"
    small = shrink(photo)
    q = paper_corners(small)
    if q is None:
        return "no paper edges"
    if loses_staffs(small, q):
        return "staffs beyond the edges"
    return q * (photo.shape[1] / SMALL)


def straighten(photo):
    q = find(photo)
    if isinstance(q, str):
        return None
    flat, back = flatten(photo, q)
    return clean(flat), back


def photos(folder, out=None):
    for path in sorted(Path(folder).glob("*.jpg")):
        photo = cv2.imread(str(path))
        q = find(photo)
        print(path.stem, q if isinstance(q, str) else q.round(2).tolist(), flush=True)
        if out and not isinstance(q, str):
            Path(out).mkdir(parents=True, exist_ok=True)
            overlay = shrink(photo)
            cv2.polylines(overlay, [np.int32(q * SMALL / photo.shape[1])], True, (0, 0, 255), 3)
            cv2.imwrite(str(Path(out) / f"{path.stem}_edges.png"), overlay)
            cv2.imwrite(str(Path(out) / f"{path.stem}.png"), clean(flatten(photo, q)[0]))


def compare(folder, out, part=None):
    """Runs the Rust example, which must be built: cargo build --release --example straighten."""
    program = REPOSITORY / "target/release/examples/straighten.exe"
    Path(out).mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(folder).glob("*.jpg"))
    for path in paths if part is None else paths[int(part)::4]:
        photo = cv2.imread(str(path))
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / "in", Path(temp) / "out"
            source.write_bytes(photo.tobytes())
            said = subprocess.run([program, source, str(photo.shape[1]), str(photo.shape[0]), target], check=True,
                                  capture_output=True, text=True).stdout.split()
            q = find(photo)
            if isinstance(q, str):
                print(path.stem, q, "| Rust:", *said, flush=True)
                assert said[0] == str(REASONS.index(q)), said
                continue
            assert said[0] == "ok", (q, said)
            values = np.array([float(v) for v in said[2:]])
            width, height = values[:2].astype(int)
            image = np.frombuffer(target.read_bytes(), np.uint8).reshape(height, width)
        expected, back = straighten(photo)
        cv2.imwrite(str(Path(out) / f"{path.stem}.png"), image)
        assert expected.shape[:2] == image.shape, (expected.shape, image.shape)
        # Where the two matrices take the corners and the middle of the page.
        points = np.array([[[0, 0], [width, 0], [width, height], [0, height], [width / 2, height / 2]]], np.float64)
        places = [cv2.perspectiveTransform(points, m) for m in (values[10:].reshape(3, 3), back)]
        off = np.abs(expected.astype(int) - image)
        print(path.stem, f"{said[1]} ms, corners off by {np.abs(values[2:10].reshape(4, 2) - q).max():.1e} pixels, matrix by "
              f"{np.abs(places[0] - places[1]).max():.1e}, {(off > 0).sum()} of {off.size} pixels differ, "
              f"by {off.max()} at most", flush=True)


def page_scene(rng, width, height):
    """A made-up photo: a sheet with staffs on a desk, tilted, sometimes in a shadow."""
    sheet = np.full((1414, 1000, 3), rng.integers(190, 250), np.uint8)
    for top in range(170, 1200, 190):
        for staff in (0, 80):
            for line in range(5):
                cv2.line(sheet, (90, top + staff + line * 9), (910, top + staff + line * 9), (40, 40, 40), 2)
            for x in range(130, 900, 45):
                y = top + staff + int(rng.integers(-1, 9)) * 5
                cv2.ellipse(sheet, (x, y), (7, 5), 0, 0, 360, (30, 30, 30), -1)
                cv2.line(sheet, (x + 6, y), (x + 6, y - 30), (30, 30, 30), 2)
        for x in (90, 910):
            cv2.line(sheet, (x, top), (x, top + 116), (40, 40, 40), 3)
    r = lambda lo, hi: rng.uniform(lo, hi)
    corners = np.float32([[r(.03, .15) * width, r(.03, .15) * height], [r(.85, .97) * width, r(.03, .15) * height],
                          [r(.85, .97) * width, r(.85, .97) * height], [r(.03, .15) * width, r(.85, .97) * height]])
    hom = cv2.getPerspectiveTransform(np.float32([[0, 0], [1000, 0], [1000, 1414], [0, 1414]]), corners)
    desk = np.empty((height, width, 3), np.uint8)
    desk[:] = rng.integers(20, 120, 3)
    scene = cv2.warpPerspective(sheet, hom, (width, height), desk, cv2.INTER_AREA, cv2.BORDER_TRANSPARENT)
    return scene


def add_shadow(rng, picture, kind):
    h, w = picture.shape[:2]
    v, u = np.mgrid[:h, :w] / np.array([h, w]).reshape(2, 1, 1)
    r = rng.uniform
    if kind == "corner":
        f = u / r(.3, .8) + v / r(.15, .5) - 1
    elif kind == "top":
        f = v - r(.15, .45) - r(-.15, .15) * u
    else:
        f = u - r(.15, .4) - r(-.1, .1) * v
    shade = 1 - (1 - r(.35, .7)) * np.clip(.5 - f / r(.004, .04), 0, 1)
    return (picture * shade[..., None]).astype(np.uint8)


def cases(recordings):
    """Made-up photos, stored whole, and the recorded real ones by name, which are private: git ignores their folder.
    Of the results, every 16th or 64th row."""
    rng = np.random.default_rng(20261223)
    said = collections.Counter()

    def put(out, name, photo, step):
        q = find(photo)
        said[q if isinstance(q, str) else "straightened"] += 1
        if isinstance(q, str):
            out[f"{name}/why"] = np.array([REASONS.index(q)], np.int32)
        else:
            image, back = straighten(photo)
            out[f"{name}/corners"] = q
            out[f"{name}/size"] = np.array([image.shape[1], image.shape[0]], np.int32)
            out[f"{name}/rows"] = image[::step]
            out[f"{name}/matrix"] = back

    made_up, private = {}, {}
    for i in range(18):
        width, height = [(900, 1200), (800, 1000), (841, 1101), (1000, 800)][i % 4]
        photo = page_scene(rng, width, height)
        if i % 3:
            photo = add_shadow(rng, photo, ("corner", "top", "side")[i // 3 % 3])
        photo &= 0xfc  # compresses better
        if i == 17:
            photo = photo[:, :799].copy()
        made_up[f"{i}/photo"] = photo
        put(made_up, str(i), photo, 16)
    for page in sorted(Path(recordings).glob("*")):
        with np.load(page / "photo/1/prepare.npz") as recorded:
            names = json.loads((page / "photo/1/prepare.json").read_text(encoding="utf-8"))
            put(private, page.name, recorded[names["input"]["array"]], 64)
    path = REPOSITORY / "crates/homr-core/tests/data/straighten.npz"
    np.savez_compressed(path, **made_up)
    if private:
        (path.parent / "private").mkdir(exist_ok=True)
        np.savez_compressed(path.parent / "private" / path.name, **private)
    print(dict(said), path.stat().st_size)


def shadows(folder):
    rng = np.random.default_rng(1)
    said = collections.Counter()
    for path in sorted(Path(folder).glob("*.jpg")):
        small = shrink(cv2.imread(str(path)))
        for kind in ("corner", "top", "side"):
            for _ in range(2):
                dark = add_shadow(rng, small, kind)
                q = paper_corners(dark)
                # Staffs are looked for in the picture without the shadow.
                said[kind, "no edges" if q is None else
                     f"cut: {loses_staffs(small, q)}, noticed: {loses_staffs(dark, q)}"] += 1
    for key, n in sorted(said.items()):
        print(*key, n)


if __name__ == "__main__":
    {"photos": photos, "compare": compare, "cases": cases, "shadows": shadows}[sys.argv[1]](*sys.argv[2:])
