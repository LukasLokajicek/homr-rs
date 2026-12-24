#!/usr/bin/env node
/** Reads pictures of pages into one MusicXML file. */
import { writeFileSync } from 'node:fs';
import { basename } from 'node:path';
import { parseArgs } from 'node:util';
import { folderHelp, folderOptions, folders } from './folders.mjs';
import { openNode } from './node.mjs';

const HELP = `node js/read.mjs <picture...> -o <out.musicxml> [options]

Reads PNG, JPEG or WebP pictures, one page each, in the given order.
  -o, --output <file>  where the MusicXML goes
  --no-straighten      leaves photos as they are: the results are then those of native homr
  --timings            writes the seconds of each stage
${folderHelp}`;

function parse() {
  try {
    const { values, positionals } = parseArgs({
      allowPositionals: true,
      options: {
        output: { type: 'string', short: 'o' },
        'no-straighten': { type: 'boolean', default: false },
        timings: { type: 'boolean', default: false },
        help: { type: 'boolean', short: 'h', default: false },
        ...folderOptions,
      },
    });
    if (values.help) {
      console.log(HELP);
      process.exit(0);
    }
    if (!positionals.length) throw new Error('No picture was given');
    if (!values.output) throw new Error('No file for the MusicXML was given (-o)');
    return { ...values, pictures: positionals };
  } catch (error) {
    console.error(`${error.message}\n\n${HELP}`);
    process.exit(2);
  }
}

const args = parse();
const seconds = (since) => ((performance.now() - since) / 1000).toFixed(1);
try {
  let started = performance.now();
  const { networks, decodePicture, createReader } = await openNode(folders(args));
  if (args.timings) console.error(`started in ${seconds(started)} s, the networks load while the first page is read`);
  if (process.stderr.isTTY)
    networks.progress = (stage, done, total) => process.stderr.write(`\r\x1b[K${stage} ${done + 1}/${total}`);

  const reader = createReader(!args['no-straighten']);
  for (const path of args.pictures) {
    started = performance.now();
    const { pixels, width, height } = await decodePicture(path);
    const decoded = seconds(started);
    const page = await reader.read(pixels, width, height, networks, false);
    networks.free();
    if (process.stderr.isTTY) process.stderr.write('\r\x1b[K');
    const what = page.staves
      ? `${page.staves} staffs in ${page.lines.length} systems, ${page.straightened ? 'straightened' : page.unbent ? 'flattened' : 'as it is'}`
      : 'no staffs, skipped';
    console.error(`${basename(path)}: ${what}, ${seconds(started)} s`);
    if (args.timings) {
      const stages = Object.entries(page.seconds).map(([stage, s]) => `${stage} ${s.toFixed(2)}`);
      console.error(`  decoding ${decoded}, ${stages.join(', ')}`);
    }
  }
  writeFileSync(args.output, reader.finish());
  await networks.release();
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
