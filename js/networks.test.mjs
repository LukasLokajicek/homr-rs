/** The host with networks that only record what they are given: node --test js/networks.test.mjs */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { howFarOff, KNOWN } from './check.mjs';
import { loadNetworks, MODELS, Networks } from './networks.mjs';

class Tensor {
  constructor(type, data, dims) {
    Object.assign(this, { type, data, dims });
  }
}
const floats = (dims, first = 0) =>
  new Tensor('float32', Float32Array.from({ length: dims.reduce((a, b) => a * b, 1) }, (_, i) => first + i), dims);
const isFreed = (tensor) => tensor.data.length === 0;

const staffImage = () => ({ data: new Float32Array(6), dims: [1, 1, 2, 3] });

test('the decoder gets what the encoder gave, and both inputs are freed', async () => {
  const context = floats([1, 4, 5], 7);
  let given;
  const encoder = { run: async ({ input }) => (assert.deepEqual(input.dims, [1, 1, 2, 3]), { output: context }) };
  const decoder = {
    async run(feeds) {
      given = [feeds.context.dims, feeds.context.data.length];
      return { tokens: new Tensor('int64', BigInt64Array.of(3n, 4n, 5n, 6n, 7n, 8n), [1, 6]), coordinates: floats([1, 2]) };
    },
  };
  const networks = new Networks({ Tensor }, { encoder, decoder });
  const image = staffImage();
  const { tokens, attention } = await networks.readStaff(image);
  assert.deepEqual(given, [[1, 4, 5], 20]);
  assert.deepEqual(tokens, Int32Array.of(3, 4, 5, 6, 7, 8));
  assert.deepEqual([...attention], [0, 1]);
  assert.ok(isFreed(context) && image.data.length === 0);
});

test('a failing decoder leaves nothing behind', async () => {
  const context = floats([1, 4, 5]);
  const decoder = { run: () => Promise.reject(new Error('no memory')) };
  const networks = new Networks({ Tensor }, { encoder: { run: async () => ({ output: context }) }, decoder });
  await assert.rejects(networks.readStaff(staffImage()), /no memory/);
  assert.ok(isFreed(context));
});

test('outputs come in the order of the model and are valid until the next call', async () => {
  const outputs = { b: floats([2]), a: floats([3]) };
  const numbers = { outputNames: ['a', 'b'], run: async () => outputs };
  const networks = new Networks({ Tensor }, { numbers });
  const inputs = () => [['crops', { data: new Float32Array(1), dims: [1] }]];
  const given = await networks.run('numbers', inputs());
  assert.deepEqual(given.map((t) => t.data.length), [3, 2]);
  numbers.run = async () => ({ a: floats([1]), b: floats([1]) });
  await networks.run('numbers', inputs());
  assert.ok(isFreed(outputs.a) && isFreed(outputs.b));
});

test('a wrong model file is refused, and loaded again at the next try', async () => {
  const ort = { InferenceSession: { create: () => assert.fail('must not be started') } };
  const loaded = [];
  const load = async (file) => (loaded.push(file), new Uint8Array(3));
  const networks = loadNetworks(ort, load, () => ['cpu'], () => assert.fail('must not be kept'));
  const run = () => networks.run('segmentation', []);
  await assert.rejects(run(), /is not the file it should be/);
  await assert.rejects(run(), /is not the file it should be/);
  assert.equal(loaded.filter((file) => file === MODELS[0].file).length, 2);
});

/** Runs a network where the graphics chip gives `numbersOf(name)`, and gives the providers of the sessions made and released. */
async function onChip(name, numbersOf) {
  const made = [];
  const released = [];
  const create = async (_bytes, { executionProviders: [provider] }) => {
    made.push(provider);
    const run = async () => ({ out: { data: Float32Array.from(numbersOf(name)), dims: [128] } });
    return { inputNames: ['in'], outputNames: ['out'], run, release: async () => released.push(provider) };
  };
  // The file is made up, so its checksum has to be too.
  const model = MODELS.find((m) => m.name === name);
  const { sha256 } = model;
  model.sha256 = '039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81';
  try {
    const networks = loadNetworks({ Tensor, InferenceSession: { create } }, async () => Uint8Array.of(1, 2, 3), () => ['webgpu', 'wasm']);
    await networks.run(name, []);
  } finally {
    model.sha256 = sha256;
  }
  return { made, released };
}

test('a network stays on a graphics chip that gives the right numbers', async () => {
  for (const name of Object.keys(KNOWN)) {
    const almost = KNOWN[name].numbers.map((v) => v * 1.0001);
    assert.deepEqual(await onChip(name, () => almost), { made: ['webgpu'], released: [] });
  }
});

test('a network moves to the processor when the graphics chip gives wrong numbers or fails', async () => {
  const wrong = [
    (name) => KNOWN[name].numbers.map((v, i) => (i % 9 ? v : -v)),
    (name) => KNOWN[name].numbers.map(() => NaN),
    (name) => KNOWN[name].numbers.map(() => 0),
    () => assert.fail('no memory'),
  ];
  for (const name of Object.keys(KNOWN)) {
    // The session on the processor is not tried out, so the last run is the one asked for.
    for (const numbersOf of wrong.slice(0, 3)) {
      assert.deepEqual(await onChip(name, numbersOf), { made: ['webgpu', 'wasm'], released: ['webgpu'] });
    }
  }
  let calls = 0;
  const failsOnce = (name) => (calls++ ? KNOWN[name].numbers : wrong[3]());
  assert.deepEqual((await onChip('segmentation', failsOnce)).made, ['webgpu', 'wasm']);
});

test('a graphics chip that was wrong once is not used again', async () => {
  const made = [];
  const create = async (_bytes, { executionProviders: [provider] }) => {
    made.push(provider);
    return { inputNames: ['in'], outputNames: ['out'], run: async () => ({ out: { data: new Float32Array(128) } }), release: async () => {} };
  };
  const models = MODELS.filter((m) => KNOWN[m.name]);
  const sums = models.map((m) => m.sha256);
  models.forEach((m) => (m.sha256 = '039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81'));
  try {
    const networks = loadNetworks({ Tensor, InferenceSession: { create } }, async () => Uint8Array.of(1, 2, 3), () => ['webgpu', 'wasm']);
    await networks.run('segmentation', []);
    await networks.run('encoder', []);
  } finally {
    models.forEach((m, i) => (m.sha256 = sums[i]));
  }
  assert.deepEqual(made, ['webgpu', 'wasm', 'wasm']);
});

test('the known numbers are there and tell a wrong result', () => {
  for (const [name, { numbers }] of Object.entries(KNOWN)) {
    assert.equal(numbers.length, 128);
    assert.equal(howFarOff(name, numbers), 0);
  }
});
