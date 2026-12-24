/** Downloads that show how far they are, go on where they broke off, and give up when nothing comes any more. */

/** Tells that a file could not be downloaded, from all other errors. */
export class DownloadError extends Error {
  name = 'DownloadError';
}

/** Answers that may be better the next time. */
const isPassing = (status) => status === 408 || status === 429 || status >= 500;

const startsAt = (response, byte) => response.headers.get('Content-Range')?.startsWith(`bytes ${byte}-`);

/** Bytes put together in one buffer of their own. */
class Collected {
  length = 0;
  #bytes;

  constructor(expected) {
    this.#bytes = new Uint8Array(expected);
  }

  add(chunk) {
    const length = this.length + chunk.length;
    if (length > this.#bytes.length) {
      const larger = new Uint8Array(Math.max(length, 2 * this.#bytes.length));
      larger.set(this.#bytes.subarray(0, this.length));
      this.#bytes = larger;
    }
    this.#bytes.set(chunk, this.length);
    this.length = length;
  }

  finish() {
    return this.length === this.#bytes.length ? this.#bytes : this.#bytes.slice(0, this.length);
  }
}

/**
 * Rejects after `seconds` without `alive()`. It counts ticks and not time, as a network that runs on this thread holds up
 * what has arrived as well.
 */
function watch(seconds, tick) {
  let left = seconds;
  let timer;
  const silent = new Promise((_, reject) => {
    timer = setInterval(() => {
      left -= 1;
      if (left <= 0) reject(new Error(`nothing came for ${seconds} seconds`));
    }, tick);
  });
  silent.catch(() => {});
  return { silent, alive: () => (left = seconds), stop: () => clearInterval(timer) };
}

/**
 * Gives a file as a Uint8Array with a buffer of its own. Fails with a DownloadError once `tries` tries in a row brought
 * nothing new.
 *
 * @param expected about how many bytes it has
 * @param onProgress is called with the bytes there are; they get fewer if the server can't go on where it stopped
 * @param options.patience seconds without any byte until the next try
 */
export async function download(url, expected, onProgress = () => {}, options = {}) {
  const { patience = 20, tries = 4, tick = 1000, fetch = globalThis.fetch } = options;
  let collected = new Collected(expected);
  /** When the file was changed last: the rest is only asked of the very same file. */
  let version;
  let problem;

  /** Whether it was the whole file. */
  async function attempt() {
    const controller = new AbortController();
    const { silent, alive, stop } = watch(patience, tick);
    const orSilent = (promise) => Promise.race([promise, silent]);
    try {
      const goesOn = version !== undefined && collected.length > 0;
      const headers = goesOn ? { Range: `bytes=${collected.length}-`, 'If-Range': version } : {};
      const response = await orSilent(fetch(url, { headers, signal: controller.signal }));
      if (goesOn && (response.status === 416 || (response.status === 206 && !startsAt(response, collected.length)))) {
        version = undefined;
        throw new Error('the server did not go on where it stopped');
      }
      if (!response.ok) {
        const error = new DownloadError(`${nameOf(url)}: ${response.status}`);
        throw isPassing(response.status) ? error : Object.assign(error, { final: true });
      }
      // The server may also begin again.
      if (response.status !== 206) collected = new Collected(expected);
      version = response.headers.get('Last-Modified') ?? undefined;
      const reader = response.body.getReader();
      for (;;) {
        const { done, value } = await orSilent(reader.read());
        if (done) return;
        alive();
        collected.add(value);
        onProgress(collected.length);
      }
    } finally {
      stop();
      controller.abort();
    }
  }

  for (let left = tries, most = 0; left > 0; left--) {
    try {
      await attempt();
      return collected.finish();
    } catch (error) {
      if (error.final) throw error;
      problem = error;
    }
    if (collected.length > most) {
      most = collected.length;
      left = tries;
    }
    if (left > 1) await new Promise((resolve) => setTimeout(resolve, (tries - left + 1) * tick));
  }
  throw new DownloadError(`${nameOf(url)} could not be downloaded: ${problem.message}`);
}

const nameOf = (url) => String(url).replace(/[?#].*$/, '').split('/').pop();

/** Adds up several downloads. `report` is called with the bytes there are and all bytes, about once per megabyte. */
export class DownloadProgress {
  #files = new Map();
  #reported = -Infinity;
  #report;

  constructor(report) {
    this.#report = report;
  }

  /** Announces a file and its size, so that the sum is right from the start. */
  expect(name, bytes) {
    this.#files.set(name, { done: 0, bytes });
  }

  update(name, done) {
    const file = this.#files.get(name);
    file.done = Math.min(done, file.bytes);
    this.#tell();
  }

  /** Whatever its size was. */
  finish(name) {
    const file = this.#files.get(name);
    file.done = file.bytes;
    this.#tell();
  }

  #tell() {
    const sum = (key) => [...this.#files.values()].reduce((all, file) => all + file[key], 0);
    const [done, total] = [sum('done'), sum('bytes')];
    if (Math.abs(done - this.#reported) < 1e6 && done < total) return;
    this.#reported = done;
    this.#report(done, total);
  }
}
