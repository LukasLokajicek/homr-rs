#!/usr/bin/env node
/**
 * Puts all that js/worker.mjs needs on a web site into one folder: serve it as it is, on the site of the page.
 *
 * Whoever serves the module has to offer its very source, so it is built here, from a commit that the folder names.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { folderHelp, folderOptions, folders, pathIn, root } from './folders.mjs';
import { MODELS } from './networks.mjs';

const { values, positionals } = parseArgs({
  options: { draft: { type: 'boolean' }, help: { type: 'boolean', short: 'h' }, ...folderOptions },
  allowPositionals: true,
});
if (values.help || positionals.length !== 1) {
  console.log(`node js/bundle.mjs <new folder> [options]\n\n  --draft              to try it out, from files that are not committed\n${folderHelp}`);
  process.exit(values.help ? 0 : 1);
}
const out = resolve(positionals[0]);
if (existsSync(out)) throw new Error(`${out} exists already`);
const { models, packages } = folders(values);

const git = (...args) => execFileSync('git', args, { cwd: root, encoding: 'utf8' }).trim();
if (!values.draft && git('status', '--porcelain')) throw new Error('Commit all changes first, or use --draft');
const source = 'https://github.com/LukasLokajicek/homr-rs';
const from = values.draft ? 'a DRAFT, not to be published' : `${source}/tree/${git('rev-parse', 'HEAD')}`;

function add(from, to) {
  mkdirSync(dirname(join(out, to)), { recursive: true });
  cpSync(from, join(out, to), { recursive: true });
}

/** The module in a new folder, without the paths of this computer that Rust puts into messages. */
function buildModule() {
  const target = 'wasm32-unknown-unknown';
  const targets = process.env.CARGO_TARGET_DIR ?? join(root, 'target');
  const cargoHome = process.env.CARGO_HOME ?? join(homedir(), '.cargo');
  const flags = JSON.stringify([`--remap-path-prefix=${cargoHome}=/cargo`]);
  const run = (program, ...args) => execFileSync(program, args, { cwd: root, stdio: 'inherit' });
  run('cargo', 'build', '--release', '--locked', '--target', target, '-p', 'homr-wasm', '--config', `target.${target}.rustflags=${flags}`);
  const folder = mkdtempSync(join(tmpdir(), 'homr-wasm-'));
  run('wasm-bindgen', '--target', 'web', '--out-dir', folder, join(targets, target, 'release/homr_wasm.wasm'));
  if (readFileSync(join(folder, 'homr_wasm_bg.wasm')).includes(homedir())) throw new Error(`The module contains ${homedir()}`);
  return folder;
}

for (const file of ['worker.mjs', 'networks.mjs', 'check.mjs', 'download.mjs']) add(join(root, 'js', file), `js/${file}`);
const built = buildModule();
for (const file of ['homr_wasm.js', 'homr_wasm_bg.wasm']) add(join(built, file), `pkg/${file}`);
rmSync(built, { recursive: true });
for (const { file, bytes, sha256 } of MODELS) {
  const path = pathIn(models, file);
  const content = readFileSync(path);
  if (content.length !== bytes || createHash('sha256').update(content).digest('hex') !== sha256) {
    throw new Error(`${path} is not the file it should be`);
  }
  add(path, `models/${file}`);
}
const ort = join(packages, 'onnxruntime-web');
for (const build of ['ort.webgpu.min.mjs', 'ort.wasm.min.mjs']) {
  add(join(ort, 'dist', build), `ort/${build}`);
  // Each build names the one it starts.
  const [started] = readFileSync(join(ort, 'dist', build), 'utf8').match(/ort-wasm-simd-threaded[a-z.]*(?=\.mjs)/);
  for (const type of ['mjs', 'wasm']) add(join(ort, 'dist', `${started}.${type}`), `ort/${started}.${type}`);
}
for (const file of ['LICENSE', 'LICENSE_EXCEPTION.md', 'LICENSE_WEIGHTS.md', 'NOTICE', 'licenses']) add(join(root, file), file);

const { version } = JSON.parse(readFileSync(join(ort, 'package.json'), 'utf8'));
writeFileSync(
  join(out, 'README.md'),
  `homr-rs for web sites: js/worker.mjs reads pictures of sheet music. onnxruntime-web is version ${version}.

The source code of js/ and pkg/ is ${from}, under AGPL-3.0 with homr's app
permission (LICENSE, LICENSE_EXCEPTION.md). models/ is under CC BY-SA 4.0 (LICENSE_WEIGHTS.md). For all else see NOTICE.
`,
);
