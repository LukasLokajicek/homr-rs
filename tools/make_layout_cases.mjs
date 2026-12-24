// Makes crates/homr-core/tests/data/layout.json: what homr-web's layout.ts answers for random input, as homr itself has
// no such step. Usage: node --experimental-transform-types tools/make_layout_cases.mjs <folder of homr-web>
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const load = (file) => import(pathToFileURL(resolve(process.argv[2], 'src/homr', file)).href);
const layout = await load('layout.ts');
const { Element, subElement, serialize } = await load('xml.ts');

let state = 20261224;
/** mulberry32, so that the cases stay the same. */
function random() {
  state = (state + 0x6d2b79f5) | 0;
  let t = Math.imul(state ^ (state >>> 15), 1 | state);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
const below = (n) => Math.floor(random() * n);
const choice = (list) => list[below(list.length)];

const strips = [];
for (let i = 0; i < 120; i++) {
  const channels = choice([1, 3]);
  const wide = i % 20 === 0;
  const [width, height] = wide ? [1990 + below(4100), 1 + below(12)] : [1 + below(12), 1 + below(60)];
  // Every byte tells its place.
  const data = Uint8Array.from({ length: width * height * channels }, (_, at) => (at * 7 + (at >> 8)) & 255);
  const bounds = [];
  let top = random() * 0.3 - 0.05;
  for (let line = below(6); line >= 0; line--) {
    // Now and then on halves of a row, and beyond the page.
    if (random() < 0.3) top = (Math.round(top * height) + 0.5) / height;
    const bottom = top + choice([0.05, 0.05, 0.1]);
    bounds.push({ top, bottom, left: choice([0.05, 0.05, 0.055, 0.06, 0.2]), right: 0.9 });
    top = bottom + choice([0.05, 0.05, 0.06, 0.075, 0.2, -0.02]);
  }
  bounds.sort(() => random() - 0.5);
  const starts = bounds.map((_, n) => n * 4).slice(0, choice([bounds.length, bounds.length, 1]));
  if (random() < 0.2) starts.push(1000);
  const offset = below(3) * 10;
  const lines = layout.linesOf(bounds, starts, offset);
  const places = lines.map((l) => [l.measure, l.top, l.bottom, l.left, l.right]);
  // The bytes of wide strips are only summed up, to keep the file small.
  const sum = (bytes) => bytes.reduce((s, b, at) => (s * 31 + b + (at & 3)) % 1000003, 0);
  const found = layout.stripsOf({ width, height, channels, data }, lines);
  strips.push([
    [width, height, channels],
    bounds.map((b) => [b.top, b.bottom, b.left, b.right]),
    starts,
    offset,
    places,
    found.map((s) => [s.measure, s.top, s.bottom, s.width, s.height, sum(s.data)]),
  ]);
}

const pages = [];
for (let i = 0; i < 150; i++) {
  const root = new Element('score-partwise');
  for (let part = below(3); part >= 0; part--) {
    const xml = subElement(root, 'part');
    for (let m = below(8); m > 0; m--) {
      const measure = subElement(xml, 'measure');
      for (let n = below(3); n > 0; n--) {
        const print = choice([{ 'new-system': 'yes' }, { 'new-page': 'yes' }, { 'new-system': 'no' }, {}]);
        subElement(measure, 'print', print);
      }
      for (let n = below(3); n > 0; n--) {
        const time = subElement(subElement(measure, 'attributes'), choice(['time', 'time', 'key']));
        if (random() < 0.9) subElement(time, 'beats').text = choice(['2', '3', '6', '3+2', '', '0']);
        if (random() < 0.9) subElement(time, 'beat-type').text = choice(['2', '4', '8', '16', ' 4 ']);
      }
    }
  }
  if (random() < 0.05) root.children = [];
  const carried = choice([null, [], [null, ['3', '4']], [['6', '8']], [['', '4']], [['x', 'y'], null]]);
  const { countMeasures, countQuarters, lineStarts } = layout;
  // A time signature without a beat type is a division by zero, which homr-web lets through as an infinite length.
  const quarters = countQuarters(root, carried);
  if (!Number.isFinite(quarters)) continue;
  pages.push([serialize(root), carried ?? [], countMeasures(root), quarters, lineStarts(root)]);
}

const texts = [];
for (let i = 0; i < 40; i++) {
  const [scale, width, height] = [0.5 + random() * 3, 400 + below(400), 500 + below(500)];
  const transform = choice([[scale, 0, 0, -scale, 0, height * scale], [0, scale, scale, 0, 5, 7]]);
  const [a, b, c, d, e, f] = transform;
  const viewport = {
    width: width * scale,
    height: height * scale,
    scale,
    convertToViewportPoint: (x, y) => [x * a + y * c + e, x * b + y * d + f],
  };
  const items = Array.from({ length: below(4) }, () => ({
    str: choice(['Concerto', ' Op. 35 ', '  ', '', '\u017elu\u0165']),
    transform: Array.from({ length: 6 }, () => random() * 300 - 20),
    width: random() * 200,
  }));
  const found = layout.textItemsOf(items, viewport).map((t) => [t.text, t.left, t.top, t.width, t.height]);
  const given = items.map((item) => [item.str, item.transform, item.width]);
  texts.push([given, [viewport.width, viewport.height, scale, transform], found]);
}

const target = fileURLToPath(new URL('../crates/homr-core/tests/data/layout.json', import.meta.url));
writeFileSync(target, `${JSON.stringify({ strips, pages, texts })}\n`);
console.log(strips.length, 'pictures,', strips.flatMap((s) => s[5]).length, 'strips,', pages.length, 'pages');
