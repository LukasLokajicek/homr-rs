/**
 * homr in a browser: the pictures, the networks on onnxruntime-web and the reading, off the page's thread.
 *
 * It is sent { files, straighten, gpu, strips }, `files` being pictures, one page each. It answers with
 * { type: 'status', text }, { type: 'progress', page, turned, half, stage, done, total }, { type: 'page', page, result } and, at the
 * end, { type: 'done', musicXml } or { type: 'error', message, kind }. After an error of the kind 'stopped' this worker
 * is of no more use, and one of the kind 'download' is that a part of the reader could not be downloaded.
 *
 * A picture that lies on its side or upside down is turned first. `turned` says by how many right angles, clockwise; all
 * places sent are those on the turned picture. If it turns out to be upside down later, the reading starts again.
 *
 * A picture of an open book is read as two pages, the left one first. All that is sent about its stages then has `half`,
 * { isRight, fold }, as each stage comes for both; it is null for a single page.
 *
 * After a stage that made something to be seen it sends { type: 'picture', page, turned, half, stage, image, corners, staffs }: see
 * StepPicture in homr-wasm.
 *
 * As long as such parts are missing it also sends { type: 'download', done, total }, in bytes, between all others: a
 * page is read as far as it goes meanwhile. Nothing is missing any more once `done` is `total`.
 */
import init, { Reader } from '../pkg/homr_wasm.js';
import { download, DownloadError, DownloadProgress } from './download.mjs';
import { loadNetworks, MODELS } from './networks.mjs';

/** An A3 page scanned at 600 dpi has about 70 million pixels. */
const MOST_PIXELS = 100e6;

const stopped = (message) => postMessage({ type: 'error', message, kind: 'stopped' });
const downloads = new DownloadProgress((done, total) => postMessage({ type: 'download', done, total }));
const status = (text) => postMessage({ type: 'status', text });

/**
 * The networks, 175 MB, stay in a cache of this site: browsers don't keep files as large as these otherwise. Only files
 * found to be right get there. Without a cache, as in some private windows, they are loaded each time.
 */
const opened = globalThis.caches?.open('homr-networks').catch(() => undefined);
/** The hash tells a changed file from the kept one of the same name. Servers of plain files ignore it. */
const addressOf = (file) => {
  const { sha256 } = MODELS.find((model) => model.file === file);
  return new URL(`../models/${file}?${sha256}`, import.meta.url).href;
};

const keptCopy = async (file) => (await opened)?.match(addressOf(file)).catch(() => undefined);

/** What could not be downloaded last. Errors come back from homr-wasm as a text only. */
let failedDownload;

async function get(url, name, expected) {
  try {
    const bytes = await download(url, expected, (done) => downloads.update(name, done));
    downloads.finish(name);
    return bytes;
  } catch (error) {
    if (error instanceof DownloadError) failedDownload = error.message;
    throw error;
  }
}

async function load(file) {
  const kept = await keptCopy(file);
  if (kept) return new Uint8Array(await kept.arrayBuffer());
  const { bytes } = MODELS.find((model) => model.file === file);
  downloads.expect(file, bytes);
  return get(addressOf(file), file, bytes);
}

async function keep(file, bytes) {
  const cache = await opened;
  try {
    if (!cache || (await cache.match(addressOf(file)))) return;
    await cache.put(addressOf(file), new Response(bytes));
  } catch {
    // No room: the reading goes on without.
  }
}

/** Drops the networks of earlier versions. */
async function dropOld() {
  const cache = await opened;
  const current = new Set(MODELS.map(({ file }) => addressOf(file)));
  for (const { url } of (await cache?.keys()) ?? []) if (!current.has(url)) await cache.delete(url);
}

/**
 * Stops the reading when the graphics card fails, as when its memory runs out. onnxruntime reports invalid calls itself
 * but only logs other errors, and wrong numbers would give wrong music.
 */
function watchGpu() {
  const { requestDevice } = GPUAdapter.prototype;
  GPUAdapter.prototype.requestDevice = async function (...options) {
    const device = await requestDevice.apply(this, options);
    device.addEventListener('uncapturederror', ({ error }) => stopped(`The graphics card failed: ${error.message}`));
    // onnxruntime destroys it itself with its last session there, as when the chip gives wrong numbers.
    device.lost.then(({ reason, message }) => {
      if (reason !== 'destroyed') stopped(`The graphics card was lost: ${message}`);
    });
    return device;
  };
}

/** The WebAssembly of each build of onnxruntime-web, and its size, which only has to be about right. */
const RUNTIMES = {
  webgpu: { file: 'ort-wasm-simd-threaded.asyncify.wasm', bytes: 28747738 },
  wasm: { file: 'ort-wasm-simd-threaded.wasm', bytes: 14848852 },
};

/**
 * Downloads onnxruntime's WebAssembly, which it would do itself, but without telling how far it is and without an end if
 * nothing comes. As a blob it takes no memory of this thread.
 */
async function loadRuntime(ort, { file, bytes }) {
  downloads.expect(file, bytes);
  const loaded = await get(new URL(`../ort/${file}`, import.meta.url).href, file, bytes);
  ort.env.wasm.wasmPaths = { wasm: URL.createObjectURL(new Blob([loaded], { type: 'application/wasm' })) };
}

/** The build of onnxruntime-web with WebGPU takes about 200 MB more memory, so it is only loaded if it is used. */
async function start(gpu) {
  status('Starting');
  const usesGpu = gpu && Boolean(await navigator.gpu?.requestAdapter().catch(() => null));
  if (usesGpu) watchGpu();
  const build = usesGpu ? 'webgpu' : 'wasm';
  const ort = await import(`../ort/ort.${build}.min.mjs`);
  ort.env.logLevel = 'error';
  // Without isolation there is no shared memory, so no threads.
  ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  await init();
  for (const { file, bytes } of MODELS) if (!(await keptCopy(file))) downloads.expect(file, bytes);
  await loadRuntime(ort, RUNTIMES[build]);
  dropOld().catch(() => {});
  // The decoder is faster on the processor.
  const onGpu = (name) => usesGpu && (name === 'segmentation' || name === 'encoder');
  return loadNetworks(ort, load, (name) => (onGpu(name) ? ['webgpu', 'wasm'] : ['wasm']), keep);
}

async function decodePicture(file) {
  const picture = await createImageBitmap(file, { imageOrientation: 'from-image', colorSpaceConversion: 'none' });
  try {
    const { width, height } = picture;
    if (width * height > MOST_PIXELS) throw new Error(`${file.name} is too large: ${width}x${height} pixels`);
    const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true });
    context.fillStyle = 'white';
    context.fillRect(0, 0, width, height);
    context.drawImage(picture, 0, 0);
    return { width, height, pixels: context.getImageData(0, 0, width, height).data };
  } finally {
    picture.close();
  }
}

let networks;
async function read({ files, straighten, gpu, strips }) {
  networks ??= await start(gpu);
  const reader = new Reader(straighten);
  try {
    for (const [index, file] of files.entries()) {
      const page = index + 1;
      let turned = 0;
      let half = null;
      networks.turn = (quarters) => {
        turned = quarters;
        half = null;
      };
      networks.half = (next) => {
        half = next;
      };
      networks.progress = (stage, done, total) => postMessage({ type: 'progress', page, turned, half, stage, done, total });
      networks.picture = (picture) => {
        const transfer = picture.image ? [picture.image.data.buffer] : [];
        postMessage({ type: 'picture', page, turned, half, ...picture }, transfer);
      };
      const { pixels, width, height } = await decodePicture(file);
      postMessage({ type: 'page', page, result: await reader.read(pixels, width, height, networks, strips) });
      networks.free();
    }
    postMessage({ type: 'done', musicXml: reader.finish() });
  } finally {
    reader.free();
  }
}

// Should homr-wasm stop for good, as when memory runs out, no promise tells it: the error only comes up here.
addEventListener('error', (event) => stopped(event.message));
addEventListener('unhandledrejection', (event) => stopped(String(event.reason?.message ?? event.reason)));

let last = Promise.resolve();
addEventListener('message', ({ data }) => {
  last = last
    .then(() => read(data))
    .catch(({ message, kind }) => {
      const missing = failedDownload !== undefined && message.includes(failedDownload);
      postMessage({ type: 'error', message, kind: missing ? 'download' : kind });
    });
});
