#!/usr/bin/env node
/** Serves the test page on this computer only, with the models and onnxruntime-web from their folders. */
import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, sep } from 'node:path';
import { parseArgs } from 'node:util';
import { folderHelp, folderOptions, folders, pathIn, root } from './folders.mjs';

const { values } = parseArgs({
  options: { port: { type: 'string', default: '8787' }, help: { type: 'boolean', short: 'h' }, ...folderOptions },
});
if (values.help) {
  console.log(`node js/serve.mjs [options]\n\n  --port <number>      8787\n${folderHelp}`);
  process.exit(0);
}
const { models, packages } = folders(values);
/** What is served, by the first part of the path: nothing else of the folders. */
const FOLDERS = {
  js: [join(root, 'js')],
  pkg: [join(root, 'pkg')],
  models,
  ort: [join(packages, 'onnxruntime-web/dist')],
};
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
};
const HEADERS = {
  // Threads of onnxruntime-web need shared memory, which browsers give only to isolated pages.
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
  'X-Content-Type-Options': 'nosniff',
  'Cache-Control': 'no-cache',
};

async function fileFor(url) {
  const path = decodeURIComponent(new URL(url, 'http://localhost').pathname);
  const [, first, ...rest] = (path === '/' ? '/js/index.html' : path).split('/');
  const type = TYPES[extname(path === '/' ? 'index.html' : path)];
  if (!Object.hasOwn(FOLDERS, first) || !type) return undefined;
  const file = pathIn(FOLDERS[first], join(...rest));
  if (!FOLDERS[first].some((folder) => file.startsWith(folder + sep))) return undefined;
  const { size } = await stat(file);
  return { file, type, size };
}

const server = createServer(async (request, response) => {
  const found = await fileFor(request.url).catch(() => undefined);
  if (!found || !['GET', 'HEAD'].includes(request.method)) {
    response.writeHead(found ? 405 : 404, HEADERS).end();
    return;
  }
  response.writeHead(200, { ...HEADERS, 'Content-Type': found.type, 'Content-Length': found.size });
  if (request.method === 'HEAD') response.end();
  else
    createReadStream(found.file)
      .on('error', () => response.destroy())
      .pipe(response);
});
server.on('error', (error) => {
  console.error(error.message);
  process.exitCode = 1;
});
server.listen(Number(values.port), '127.0.0.1', () => console.log(`http://127.0.0.1:${server.address().port}/`));
