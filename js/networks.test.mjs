/** The host with networks that only record what they are given: node --test js/networks.test.mjs */
import assert from 'node:assert/strict';
import { test } from 'node:test';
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
