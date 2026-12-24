/** Downloads from a server that behaves badly in all ways: node --test js/download.test.mjs */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { test } from 'node:test';
import { download, DownloadError, DownloadProgress } from './download.mjs';

const FILE = Uint8Array.from({ length: 300_000 }, (_, i) => (i * 7919) >> 3);
const CHANGED = 'Thu, 24 Dec 2026 22:00:00 GMT';
const FAST = { patience: 5, tries: 3, tick: 20 };

/** Runs `use` with the address of a server that answers the n-th request with the n-th answer, and then the last one. */
async function withServer(answers, use) {
  const requests = [];
  const server = createServer((request, response) => {
    requests.push(request.headers);
    answers[Math.min(requests.length, answers.length) - 1](request, response);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  try {
    await use(`http://127.0.0.1:${server.address().port}/models/net.onnx?123`, requests);
  } finally {
    server.closeAllConnections();
    server.close();
  }
}

const whole = (_, response) =>
  response.writeHead(200, { 'Content-Length': FILE.length, 'Last-Modified': CHANGED }).end(FILE);
/** Only gives the first bytes, then breaks off or stays silent. */
const part = (length, end) => (_, response) => {
  response.writeHead(200, { 'Content-Length': FILE.length, 'Last-Modified': CHANGED });
  response.write(FILE.subarray(0, length), () => setTimeout(() => end(response), 10));
};
const breakOff = (response) => response.destroy();
const staySilent = () => {};
const rest = (request, response) => {
  const from = Number(/^bytes=(\d+)-$/.exec(request.headers.range)[1]);
  response
    .writeHead(206, { 'Content-Range': `bytes ${from}-${FILE.length - 1}/${FILE.length}`, 'Last-Modified': CHANGED })
    .end(FILE.subarray(from));
};
const status = (code) => (_, response) => response.writeHead(code).end();

test('gives the file in a buffer of its own, whatever size was expected', async () => {
  await withServer([whole], async (url) => {
    for (const expected of [FILE.length, 10, 2 * FILE.length]) {
      const seen = [];
      const bytes = await download(url, expected, (done) => seen.push(done), FAST);
      assert.deepEqual(bytes, FILE);
      assert.equal(bytes.buffer.byteLength, FILE.length);
      assert.equal(seen.at(-1), FILE.length);
    }
  });
});

for (const [how, end] of [['breaks off', breakOff], ['falls silent', staySilent]]) {
  test(`goes on where a download ${how}`, async () => {
    await withServer([part(100_000, end), rest], async (url, requests) => {
      assert.deepEqual(await download(url, FILE.length, undefined, FAST), FILE);
      assert.equal(requests.length, 2);
      assert.equal(requests[1].range, 'bytes=100000-');
      assert.equal(requests[1]['if-range'], CHANGED);
    });
  });
}

test('begins again if the server does, or can not go on', async () => {
  const wrongPart = (_, response) => response.writeHead(206, { 'Content-Range': 'bytes 5-9/300000' }).end('wrong');
  for (const answer of [[], [status(416)], [wrongPart]]) {
    await withServer([part(100_000, breakOff), ...answer, whole], async (url) => {
      assert.deepEqual(await download(url, FILE.length, undefined, FAST), FILE);
    });
  }
});

test('gives up when nothing comes, but not while something does', async () => {
  await withServer([staySilent], async (url, requests) => {
    const failing = download(url, FILE.length, undefined, FAST);
    await assert.rejects(failing, (error) => error instanceof DownloadError && /net\.onnx.*nothing came/.test(error.message));
    assert.equal(requests.length, 3);
  });
  // More breaks than tries in a row are allowed, each after some new bytes.
  const step = 50_000;
  const some = (request, response) => {
    const from = Number(/\d+/.exec(request.headers.range)?.[0] ?? 0);
    const headers = { 'Content-Range': `bytes ${from}-${FILE.length - 1}/${FILE.length}`, 'Last-Modified': CHANGED };
    response.writeHead(from ? 206 : 200, { ...headers, 'Content-Length': FILE.length - from });
    response.write(FILE.subarray(from, from + step), () =>
      setTimeout(() => (from + step >= FILE.length ? response.end() : response.destroy()), 10));
  };
  await withServer([some], async (url, requests) => {
    assert.deepEqual(await download(url, FILE.length, undefined, FAST), FILE);
    assert.equal(requests.length, 6);
  });
});

test('a thread that is busy for long does not count as silence', async () => {
  const slow = (_, response) => {
    response.writeHead(200, { 'Content-Length': FILE.length });
    response.write(FILE.subarray(0, 10));
    setTimeout(() => response.end(FILE.subarray(10)), 30);
  };
  await withServer([slow], async (url, requests) => {
    const loading = download(url, FILE.length, undefined, FAST);
    await new Promise((resolve) => setTimeout(resolve, 25));
    for (const until = performance.now() + 400; performance.now() < until; );
    assert.deepEqual(await loading, FILE);
    assert.equal(requests.length, 1);
  });
});

test('tries again after errors that may pass, and only after those', async () => {
  await withServer([status(503), whole], async (url) => {
    assert.deepEqual(await download(url, FILE.length, undefined, FAST), FILE);
  });
  await withServer([status(404), whole], async (url, requests) => {
    await assert.rejects(download(url, FILE.length, undefined, FAST), { name: 'DownloadError', message: 'net.onnx: 404' });
    assert.equal(requests.length, 1);
  });
});

test('progress adds up all files from the start and ends at the total', () => {
  const reports = [];
  const progress = new DownloadProgress((done, total) => reports.push([done, total]));
  progress.expect('a', 5e6);
  progress.expect('b', 10e6);
  progress.update('a', 2e6);
  progress.update('a', 2.5e6); // less than a megabyte more
  progress.update('a', 9e6); // larger than expected
  progress.finish('a');
  progress.update('b', 4e6);
  progress.finish('b');
  assert.deepEqual(reports, [[2e6, 15e6], [5e6, 15e6], [9e6, 15e6], [15e6, 15e6]]);
});
