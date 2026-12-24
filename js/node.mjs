/** homr in Node: onnxruntime-node for the networks, @napi-rs/canvas for the pictures. */
import { readFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { isMainThread } from 'node:worker_threads';
import { initSync, Reader } from '../pkg/homr_wasm.js';
import { pathIn, root } from './folders.mjs';
import { loadNetworks } from './networks.mjs';

/** An A3 page scanned at 600 dpi has about 70 million pixels. */
const MOST_PIXELS = 100e6;

/**
 * onnxruntime-node sends data about the computer to Microsoft unless this is set in the environment of the process
 * before it loads. A thread only has a copy of the environment, so it can't set it.
 */
function switchOffTelemetry() {
  if (isMainThread) process.env.ORT_DISABLE_TELEMETRY = '1';
  else if (process.env.ORT_DISABLE_TELEMETRY !== '1') throw new Error('Set ORT_DISABLE_TELEMETRY=1 in the main thread');
}

/** Gives a function that makes readers, the networks, and a function that decodes picture files. */
export async function openNode({ models, packages }) {
  switchOffTelemetry();
  const require = createRequire(join(packages, 'here.js'));
  const ort = require('onnxruntime-node');
  const { createCanvas, loadImage } = require('@napi-rs/canvas');
  initSync({ module: readFileSync(join(root, 'pkg/homr_wasm_bg.wasm')) });

  // A copy: small files share one buffer in Node, and loadNetworks frees the buffer.
  const load = async (file) => new Uint8Array(await readFile(pathIn(models, file)));
  const networks = loadNetworks(ort, load, () => ['cpu']);

  /** The pixels of a PNG, JPEG or WebP in RGBA, the right way up, on white. */
  async function decodePicture(path) {
    const picture = await loadImage(await readFile(path));
    const { width, height } = picture;
    if (width * height > MOST_PIXELS) throw new Error(`${path} is too large: ${width}x${height} pixels`);
    const context = createCanvas(width, height).getContext('2d');
    context.fillStyle = 'white';
    context.fillRect(0, 0, width, height);
    context.drawImage(picture, 0, 0);
    return { width, height, pixels: context.getImageData(0, 0, width, height).data };
  }

  return { networks, decodePicture, createReader: (straighten) => new Reader(straighten) };
}
