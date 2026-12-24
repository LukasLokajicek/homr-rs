"""Makes crates/homr-core/tests/data/music_xml.npz: the MusicXML that native homr writes for random tokens, the pieces
its relieur joins from pages, and what Python's ElementTree reads. The pieces of recorded pages are private and go to
the folder private/ there, which git ignores; without recordings they are left out. Run with a Python that has homr
a48efea.

Usage: python tools/make_music_xml_cases.py <recordings> [seed] [times as many cases]"""
import json
import random
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import homr.music_xml.builder as builder
import homr.relieur as relieur
import homr.transformer.vocabulary as V
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml, last_time_signatures

recordings = Path(sys.argv[1])
rnd = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20261224)
times = int(sys.argv[3]) if len(sys.argv) > 3 else 1
S = V.EncodedSymbol
builder.eprint = relieur.eprint = V.eprint = lambda *a: None

vocabulary = V.Vocabulary()
rhythms, pitches, lifts, articulations, slurs, positions = [
    list(getattr(vocabulary, b)) for b in ("rhythm", "pitch", "lift", "articulation", "slur", "position")]
few_pitches = ["C4", "D4", "E4", "F4", "B4", "C5"]
CHORD = S("chord")
common = {
    "note": ["note_4", "note_8", "note_8", "note_16", "note_2", "note_4.", "note_8.", "note_12", "note_12", "note_6",
             "note_1", "note_32", "note_8G", "note_16G", "note_20", "note_24"],
    "rest": ["rest_4", "rest_8", "rest_1", "rest_2", "rest_12", "rest_0", "rest_4."],
    "sign": ["clef_G2", "clef_F4", "clef_G2_8vb", "keySignature_2", "keySignature_-3", "keySignature_0", "newline",
             "timeSignature/4", "timeSignature/8", "timeSignature3/4", "dynamic_p", "dynamic_empty", "octaveShift_8va",
             "octaveShift_8vb", "octaveShiftStop", "voltaStart", "voltaStop", "voltaDiscontinue", "measureRest",
             "rest_3m", "rest_5m"],
    "bar": ["barline"] * 8 + ["doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd", "repeatEndStart"],
}


def note(rhythm, position, slur=None):
    is_rest = rhythm.startswith("rest")
    s = S(rhythm, "_" if is_rest else rnd.choice(few_pitches), "_" if rnd.random() < 0.6 or is_rest else
          rnd.choice(["#", "b", "N", "##", "bb"]), rnd.choice(articulations[1:]) if rnd.random() < 0.15 else "_",
          slur if slur and not is_rest else rnd.choice(slurs[1:]) if rnd.random() < 0.3 else "_", position)
    if rnd.random() < 0.3:
        s.image_coordinates = (rnd.randint(-8, 8000) / 4, rnd.randint(-8, 8000) / 4)
    return s


def sign(rhythm, position):
    if not V.has_rhythm_symbol_a_position(rhythm) and rhythm != "measureRest":
        return S(rhythm)
    modifier = rnd.choice(["_", "dynamic_piu", "dynamic_dolce"]) if rhythm.startswith("dynamic") else "_"
    return S(rhythm, "_", "_", modifier, "_", position)


def join(group):
    return [t for i, s in enumerate(group) for t in ([CHORD] if i else []) + [s]]


def musical(staves, groups):
    """Mostly what the decoder gives, with beams that go over some notes."""
    result, beam = [], 0
    places = ["upper", "upper", "upper2"] + (["lower", "lower", "lower2"] if staves == 2 else [])
    if rnd.random() < 0.8:
        result += join([sign("clef_G2", "upper")] + ([sign("clef_F4", "lower")] if staves == 2 else []))
        result += [sign(rnd.choice(["keySignature_1", "keySignature_-2"]), ".")] if rnd.random() < 0.7 else []
        result += [sign(rnd.choice(["timeSignature/4", "timeSignature/8", "timeSignature/2"]), ".")] \
            if rnd.random() < 0.7 else []
    for _ in range(groups):
        kind = rnd.random()
        if kind < 0.15:
            result.append(S(rnd.choice(common["bar"])))
        elif kind < 0.25:
            chosen = rnd.choice(common["sign"])
            result += join([sign(chosen, rnd.choice(places)) for _ in range(rnd.choice([1, 1, 2]))])
        else:
            group = []
            for place in rnd.sample(places, rnd.choice([1, 1, 2, 3][:len(places)])):
                rhythm = rnd.choice(common["note" if rnd.random() < 0.85 else "rest"])
                state = None
                if rnd.random() < 0.5:
                    state = ["beamStart", "beamContinue", "beamContinue", "beamStop"][beam % 4]
                    beam += 1
                group += [note(rhythm, place, state) for _ in range(rnd.choice([1, 1, 1, 2, 3]))]
            if rnd.random() < 0.05:
                group.insert(rnd.randrange(len(group) + 1), sign(rnd.choice(common["sign"] + common["bar"]), "lower"))
            result += join(group)
    return result


def anything(count):
    """Any token of the vocabulary with any others."""
    result = []
    for _ in range(count):
        rhythm = rnd.choice(rhythms[3:] + ["chord"] * 40 + ["barline"] * 20)
        if "G" in rhythm and rnd.random() < 0.95:
            rhythm = "note_4"
        lift = rnd.choice(lifts)
        result.append(S(rhythm, rnd.choice(pitches), lift, rnd.choice(articulations), rnd.choice(slurs),
                        rnd.choice(positions)))
    return result


def generated(staffs, title, args, inherited):
    fields = [[[str(s), s.image_coordinates] for s in staff] for staff in staffs]
    try:
        root = generate_xml(XmlGeneratorArguments(args[0], args[1], args[2]), staffs, title, inherited)
        xml, last = ET.tostring(root, encoding="unicode"), last_time_signatures(root)
    except (KeyError, ValueError, IndexError, ZeroDivisionError):
        xml = last = None
    cases.append([fields, title, args, inherited, xml, last])
    return xml


cases, small_pages = [], []
for i in range(260 * times):
    parts = rnd.choice([1, 1, 1, 2, 3])
    make = (lambda: anything(rnd.randint(1, 40))) if i % 5 == 4 else \
        (lambda: musical(rnd.choice([1, 2]), rnd.randint(0, 30)))
    inherited = rnd.choice([None, None, [("3", "4"), None], [None, ("2", "2")], [("6", "8")], [("x", "4"), ("4", "0")]])
    xml = generated([make() for _ in range(parts)], rnd.choice(["", "Ode & <Joy>", "Příliš \"žluťoučký\""]),
                    [rnd.random() < 0.2, rnd.choice([None, None, 0, 90]), rnd.choice([None, 0, 120])], inherited)
    if xml and i % 5 != 4:
        small_pages.append(xml)


def joined(pages):
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder) / f"{i}.musicxml" for i in range(len(pages))]
        for path, page in zip(paths, pages):
            path.write_text(page, encoding="utf8")
        root, _, _ = relieur.process_concat([str(p) for p in paths])
        return ET.tostring(root, encoding="unicode")


# Pages of real photos, by their numbers in the order of the recordings.
recorded = [json.loads(p.read_text(encoding="utf8"))["xml"]["xml"]
            for p in sorted(recordings.glob("*/*/*/pageXml.json"))]
n = len(recorded)
photos = [[i, (i + 1) % n] for i in range(n)] + [[i, i] for i in range(0, n, 3)]
private = {
    "photos": [[pages, joined([recorded[i] for i in pages])] for pages in photos],
    "all_photos": joined(recorded),
} if recorded else {}
out = {"generated": cases, "joined": []}
for _ in range(60 * times):
    pages = [rnd.choice(small_pages) for _ in range(rnd.choice([1, 2, 2, 3, 4]))]
    # What homr never writes but relieur handles.
    if rnd.random() < 0.3:
        old, new = rnd.choice([("<divisions>4</divisions>", "<divisions />"), ("<clef number=", "<key /><clef number="),
                               ("</time>", "<senza-misura /></time>"), ("</fifths>", "</fifths><mode>minor</mode>"),
                               ('number="2"', 'number="1"'), ("<line>4</line>", "<line>3</line>")])
        pages = [page.replace(old, new, rnd.choice([1, -1])) for page in pages]
    out["joined"].append([pages, joined(pages)])
documents = [
    "<a/>", "<a></a>", "<a> x </a>\n",
    "\ufeff<?xml version='1.0'?>\r\n<!DOCTYPE a SYSTEM \"b.dtd\">\r\n<a>1\r\n2\r3</a>",
    '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "partwise.dtd">\n'
    '<a b = \'c"\' d="1\n2"/>',
    "<!DOCTYPE a [<!ELEMENT a ANY>]><a/>", "<a>x<!-- <b> -->y<b/>t<!---->u<c />v</a><!-- end -->",
    "<a b='&#10;&#x9;&amp;&lt;&gt;&quot;&apos;'>&#233;&amp;&lt;&gt;&quot;&apos;\u010d</a>",
    "<a><![CDATA[<b>&amp;]]>c</a>",
    "<a><?pi x?>b</a >", "", "x", "<a>",
    "<a></b>", "<a/><b/>", "<a/>x", "</a>", "<a", "<a b>", "<a b=1/>", "<a b='1' b='2'/>",
    "<a>&nope;</a>", "<a>&amp</a>", "<a b='<'/>", "< a/>", "<a b='1/>", "<a><!-- </a>", "x<a/>",
]
out["documents"] = []
for document in documents:
    try:
        text = ET.tostring(ET.fromstring(document.encode("utf8")), encoding="unicode")
    except ET.ParseError:
        text = None
    out["documents"].append([document, text])

path = Path(__file__).parent.parent / "crates/homr-core/tests/data/music_xml.npz"
np.savez_compressed(path, cases=np.frombuffer(json.dumps(out).encode(), np.uint8))
if private:
    (path.parent / "private").mkdir(exist_ok=True)
    np.savez_compressed(path.parent / "private" / path.name, cases=np.frombuffer(json.dumps(private).encode(), np.uint8))
print(path.stat().st_size, "bytes;", len(cases), "generated,", sum(c[4] is None for c in cases), "of them errors;",
      len(photos), "pairs of photos;", len(out["joined"]), "small pieces;", [d for d in out["documents"]][9:])
